import ast
import copy
import json
import re

import pytest

from metaclaw_hfss import (
    AedtDocument, SCENE_SCHEMA, SceneSpecError, cavity_filter_scene, create_cavity_filter_project,
    create_from_scene_spec, create_patch_antenna_project, create_unit_cell_project, diagnose_project,
    emit_pyaedt_script, patch_antenna_scene, unit_cell_scene,
)
from metaclaw_hfss.aedt_doc import AedtError

# Hfss / modeler / object members used by the emitted script, each confirmed to exist with these
# keyword names in PyAEDT 1.0.1 (ansys.aedt.core) by signature inspection, without starting AEDT.
VERIFIED_PYAEDT_CALLS = {
    "hfss.modeler.create_box", "hfss.modeler.create_rectangle", "hfss.modeler.create_cylinder",
    "hfss.materials.exists_material", "hfss.materials.add_material",
    "hfss.assign_radiation_boundary_to_objects", "hfss.assign_perfecte_to_sheets",
    "hfss.assign_perfecth_to_sheets", "hfss.lumped_port", "hfss.wave_port",
    "hfss.auto_assign_lattice_pairs", "hfss.create_floquet_port", "hfss.create_setup",
    "hfss.create_linear_count_sweep", "hfss.save_project", "hfss.release_desktop",
}


def saved(tmp_path, builder, name, **parameters):
    path = tmp_path / f"{name}.aedt"
    built = builder(path, **parameters)
    data = path.read_bytes()
    loaded = AedtDocument.load(path)
    assert loaded.to_bytes() == data == built.to_bytes()
    assert AedtDocument.parse(loaded.to_text()).to_text() == loaded.to_text()
    report = diagnose_project(path)
    assert report.errors == [] and report.warnings == [], report.codes()
    assert report.codes() == ["NOT_NATIVE_SAVED"]
    return loaded, loaded.inspect()


def test_patch_antenna_project(tmp_path):
    doc, info = saved(tmp_path, create_patch_antenna_project, "patch")
    assert info["aedt_version"] == "2025.2" and info["project_name"] == "patch"
    assert [m["name"] for m in info["materials"]] == ["FR4_epoxy", "vacuum"]
    (design,) = info["designs"]
    assert design["name"] == "PatchAntenna" and design["solution_type"] == "DrivenModal"
    variables = {v["name"]: v["value"] for v in design["variables"]}
    assert variables["f0"] == "2.45GHz" and variables["sub_h"] == "1.6mm"
    # Transmission-line model for FR-4 at 2.45 GHz: about 37.2 mm wide and 28.8 mm long.
    assert float(variables["patch_w"][:-2]) == pytest.approx(37.23, abs=0.05)
    assert float(variables["patch_l"][:-2]) == pytest.approx(28.8, abs=0.3)
    assert float(variables["feed_w"][:-2]) == pytest.approx(3.06, abs=0.1)
    objects = {o["name"]: o for o in design["objects"]}
    assert list(objects) == ["Substrate", "Ground", "Patch", "Feed", "PortSheet", "AirBox"]
    assert objects["Substrate"]["material"] == "FR4_epoxy" and objects["AirBox"]["material"] == "vacuum"
    assert all(o["model"] and not o["kernel_dependent"] for o in objects.values())
    assert len({o["id"] for o in objects.values()}) == 6
    assert [(b["name"], b["type"]) for b in design["boundaries"]] == [
        ("GroundPEC", "Perfect E"), ("TracePEC", "Perfect E"), ("Radiation", "Radiation")]
    trace = design["boundaries"][1]
    assert trace["objects"] == [objects["Patch"]["id"], objects["Feed"]["id"]]
    assert design["boundaries"][2]["objects"] == [objects["AirBox"]["id"]]
    (port,) = design["excitations"]
    assert (port["name"], port["type"], port["impedance"], port["modes"]) == ("Port1", "Lumped Port", "50ohm", 1)
    (setup,) = design["setups"]
    assert (setup["frequency_ghz"], setup["max_passes"], setup["max_delta_s"]) == (2.45, 12, 0.02)
    (sweep,) = setup["sweeps"]
    assert (sweep["type"], sweep["start_ghz"], sweep["stop_ghz"], sweep["count"]) == ("Interpolating", 1.96, 2.94, 201)
    # The created project accepts every text mutation.
    doc.set_variable(None, "patch_l", "28mm")
    doc.set_material("FR4_epoxy", permittivity=4.3)
    doc.set_object_model_flag(None, "AirBox", False)
    doc.upsert_sweep(None, "Setup1", "Sweep1", 2.2, 2.7, 51, "Discrete")
    assert AedtDocument.parse(doc.to_text()).to_text() == doc.to_text()


def test_cavity_filter_project(tmp_path):
    _, info = saved(tmp_path, create_cavity_filter_project, "cavity", freq_ghz=10.0, order=4)
    (design,) = info["designs"]
    names = [o["name"] for o in design["objects"]]
    assert names == ["FeedIn", "Iris0", "Cavity1", "Iris1", "Cavity2", "Iris2", "Cavity3", "Iris3", "Cavity4",
                     "Iris4", "FeedOut", "PortSheet1", "PortSheet2"]
    assert {o["material"] for o in design["objects"]} == {"vacuum"}
    assert design["boundaries"] == []                       # closed structure: default outer conductor
    assert [(e["name"], e["type"], e["modes"]) for e in design["excitations"]] == [
        ("Port1", "Wave Port", 1), ("Port2", "Wave Port", 1)]
    variables = {v["name"]: v["value"] for v in design["variables"]}
    assert float(variables["wg_a"][:-2]) == pytest.approx(22.48, abs=0.01)
    assert {f"iris_w{k}" for k in range(5)} <= set(variables)
    assert design["setups"][0]["sweeps"][0]["count"] == 401


def test_unit_cell_project(tmp_path):
    _, info = saved(tmp_path, create_unit_cell_project, "cell", freq_ghz=77.0)
    (design,) = info["designs"]
    assert [(b["name"], b["type"]) for b in design["boundaries"]] == [
        ("GroundPEC", "Perfect E"), ("PatchPEC", "Perfect E"), ("LatticeX", "Lattice Pair"), ("LatticeY", "Lattice Pair")]
    assert [(e["name"], e["type"], e["modes"]) for e in design["excitations"]] == [("FloquetPort1", "Floquet Port", 2)]
    ids = {o["name"]: o["id"] for o in design["objects"]}
    assert design["boundaries"][2]["objects"] == [ids["WallXm"], ids["WallXp"]]
    variables = {v["name"]: v["value"] for v in design["variables"]}
    assert float(variables["period"][:-2]) == pytest.approx(299.792458 / 77 / 2, abs=1e-5)
    assert [m["name"] for m in info["materials"]] == ["Rogers RT/duroid 5880 (tm)", "vacuum"]
    assert design["setups"][0]["frequency_ghz"] == 77.0


def test_creation_is_deterministic_and_parameterized():
    assert create_patch_antenna_project().to_text() == create_patch_antenna_project().to_text()
    a = create_patch_antenna_project(freq_ghz=5.8, substrate="MyLaminate", eps_r=3.0, loss_tangent=0.001,
                                     substrate_height_mm=0.508, design="Patch58")
    assert a.design_names() == ["Patch58"]
    laminate = next(m for m in a.materials() if m["name"] == "MyLaminate")
    assert laminate["permittivity"] == "3" and laminate["dielectric_loss_tangent"] == "0.001"
    assert diagnose_project(a).ok
    stamped = create_from_scene_spec(patch_antenna_scene(), created="Mon Dec 07 10:00:00 2026", aedt_version=(2024, 2))
    assert stamped.aedt_version == "2024.2" and stamped.project.get("Created") == "Mon Dec 07 10:00:00 2026"


@pytest.mark.parametrize("call", [
    lambda: create_patch_antenna_project(freq_ghz=0),
    lambda: create_patch_antenna_project(freq_ghz=float("nan")),
    lambda: create_patch_antenna_project(substrate="Mystery"),
    lambda: create_patch_antenna_project(substrate_height_mm=-1),
    lambda: create_cavity_filter_project(order=0),
    lambda: create_cavity_filter_project(order=2.5),
    lambda: create_cavity_filter_project(freq_ghz=10, waveguide_width_mm=5),      # below cutoff
    lambda: create_unit_cell_project(period_mm=1.0, patch_mm=2.0),
])
def test_templates_refuse_unusable_parameters(call):
    with pytest.raises(SceneSpecError):
        call()


def test_save_does_not_replace_an_existing_project(tmp_path):
    path = tmp_path / "p.aedt"
    create_patch_antenna_project(path)
    with pytest.raises(AedtError, match="exists"):
        create_patch_antenna_project(path)
    create_patch_antenna_project(path, overwrite=True, freq_ghz=5.0)
    assert AedtDocument.load(path).setups()[0]["frequency_ghz"] == 5.0


# ----- scene specification

def minimal_scene():
    return {
        "schema": SCENE_SCHEMA, "design": "Stub", "units": "mm",
        "variables": {"L": "10mm"},
        "materials": ["copper", {"name": "Foam", "permittivity": 1.05, "dielectric_loss_tangent": 0.0005}],
        "objects": [
            {"name": "Block", "type": "box", "material": "Foam", "position": [0, 0, 0], "size": ["L", 5, 2.5]},
            {"name": "Pin", "type": "cylinder", "material": "copper", "center": [5, 2.5, 0], "radius": 0.5, "height": 2.5},
            {"name": "Sheet", "type": "rectangle", "axis": "X", "position": [0, 0, 0], "size": [5, 2.5]},
            {"name": "Guide", "type": "box", "material": "vacuum", "model": False,
             "position": [0, 0, 0], "size": [1, 1, 1]},
        ],
        "boundaries": [{"name": "P1", "type": "lumped_port", "objects": ["Sheet"],
                        "integration_line": [[0, 2.5, 0], [0, 2.5, 2.5]], "impedance_ohm": 75}],
        "setup": {"freq_ghz": 3.0},
    }


def test_create_from_scene_spec():
    doc = create_from_scene_spec(minimal_scene())
    info = doc.inspect()["designs"][0]
    objects = {o["name"]: o for o in info["objects"]}
    assert objects["Pin"]["solve_inside"] is False and objects["Block"]["solve_inside"] is True
    assert objects["Guide"]["model"] is False and objects["Pin"]["operations"] == ["Cylinder"]
    assert [m["name"] for m in doc.materials()] == ["copper", "Foam", "vacuum"]
    assert info["excitations"][0]["impedance"] == "75ohm"
    assert info["setups"][0]["sweeps"] == [] and info["setups"][0]["max_passes"] == 10
    text = doc.to_text()
    assert "XSize='L'" in text and "YSize='5mm'" in text and "Radius='0.5mm'" in text
    report = diagnose_project(doc)
    assert report.ok and report.codes("warning") == ["NO_OPEN_BOUNDARY", "MISSING_SWEEP"]


@pytest.mark.parametrize("edit, message", [
    (lambda s: s.update(schema="other/1"), "schema"),
    (lambda s: s.update(extra=1), "unknown scene keys"),
    (lambda s: s.update(solution_type="Eigenmode"), "AEDT engine"),
    (lambda s: s.update(units="furlong"), "units"),
    (lambda s: s.update(objects=[]), "no objects"),
    (lambda s: s["objects"].append({"name": "Block", "type": "box", "position": [0, 0, 0], "size": [1, 1, 1]}), "repeated"),
    (lambda s: s["objects"].append({"name": "Mesh", "type": "stl", "path": "a.stl"}), "AEDT engine"),
    (lambda s: s["objects"][0].update(material="Mystery"), "not defined"),
    (lambda s: s["objects"][0].update(size=[1, 2]), "3 components"),
    (lambda s: s["objects"][0].update(position=[0, 0, "a'b"]), "invalid expression"),
    (lambda s: s["boundaries"][0].update(objects=["Ghost"]), "must exist"),
    (lambda s: s["boundaries"][0].update(type="magic"), "type must be"),
    (lambda s: s["boundaries"][0].pop("integration_line"), "integration_line"),
    (lambda s: s["boundaries"][0].update(integration_line=[[0, 0, 0], [0, 0, 0]]), "zero length"),
    (lambda s: s.pop("setup"), "freq_ghz"),
    (lambda s: s.update(setup={"freq_ghz": -1}), "setup or sweep"),
    (lambda s: s.update(sweep={"start_ghz": 4, "stop_ghz": 2}), "setup or sweep"),
    (lambda s: s.update(boundaries=[]), "MISSING_EXCITATION"),
    (lambda s: s.update(materials=["Mystery"]), "not a standard material"),
    (lambda s: s.update(variables={"bad name": 1}), "invalid variable name"),
])
def test_scene_spec_is_validated(edit, message):
    scene = minimal_scene()
    edit(scene)
    with pytest.raises(SceneSpecError, match=re.escape(message)):
        create_from_scene_spec(scene)


def test_strict_can_be_relaxed_for_partial_scenes():
    scene = minimal_scene()
    scene["boundaries"] = []
    doc = create_from_scene_spec(scene, strict=False)
    assert diagnose_project(doc).codes("error") == ["MISSING_EXCITATION"]


def test_scene_is_not_modified():
    scene = patch_antenna_scene()
    snapshot = copy.deepcopy(scene)
    create_from_scene_spec(scene)
    emit_pyaedt_script(scene, "C:/work/p.aedt")
    assert scene == snapshot and json.loads(json.dumps(scene)) == scene


# ----- PyAEDT script emitter

@pytest.mark.parametrize("scene_builder", [patch_antenna_scene, cavity_filter_scene, unit_cell_scene, minimal_scene])
def test_emitted_script_is_valid_python_that_does_nothing_on_import(scene_builder):
    script = emit_pyaedt_script(scene_builder(), "C:/example/model.aedt", aedt_version="2025.2")
    tree = ast.parse(script)
    top = [type(node).__name__ for node in tree.body]
    assert set(top) <= {"Expr", "Import", "ImportFrom", "Assign", "FunctionDef", "If"}
    guard = tree.body[-1]
    assert isinstance(guard, ast.If) and "__main__" in ast.unparse(guard.test)
    assert "from ansys.aedt.core import Hfss" in script
    assert "non_graphical=CONFIG['non_graphical']" in script and "release_desktop(close_projects=True, close_desktop=True)" in script
    used = set(re.findall(r"\b(hfss(?:\.modeler|\.materials)?\.[a-z_]+)\(", script))
    assert used == VERIFIED_PYAEDT_CALLS
    # The embedded configuration reproduces the scene and target exactly.
    namespace = {}
    config_line = next(line for line in script.splitlines() if line.startswith("CONFIG = "))
    exec("import json\n" + config_line, namespace)
    config = namespace["CONFIG"]
    assert config["version"] == "2025.2" and config["non_graphical"] is True
    assert config["project"].replace("\\", "/") == "C:/example/model.aedt"
    assert config["scene"]["design"] == scene_builder().get("design")


def test_script_builds_unit_cell_boundaries_from_region_faces():
    script = emit_pyaedt_script(unit_cell_scene(), "C:/work/cell.aedt", non_graphical=False)
    namespace = {}
    exec("import json\n" + next(l for l in script.splitlines() if l.startswith("CONFIG = ")), namespace)
    scene = namespace["CONFIG"]["scene"]
    assert namespace["CONFIG"]["non_graphical"] is False
    helper = [o["name"] for o in scene["objects"] if o["text_only"]]
    assert helper == ["FloquetSheet", "WallXm", "WallXp", "WallYm", "WallYp"]
    assert all(b["region"] == "AirBox" for b in scene["boundaries"] if b["type"] in ("lattice_pair", "floquet_port"))


def test_script_emitter_validates_the_scene():
    with pytest.raises(SceneSpecError):
        emit_pyaedt_script({"objects": []}, "C:/work/p.aedt")
