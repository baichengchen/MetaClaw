from __future__ import annotations

import copy
import builtins
import inspect
import json
from metaclaw_hfss.runtime import native_protocol as native_data
import shutil
import sys
import types
import unittest
from unittest import mock
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adapters.hfss_adapter import HfssPyaedtAdapter, render_hfss_pyaedt_script  # noqa: E402
from adapters.hfss_adapter import (  # noqa: E402
    _hfss_parameter_contract,
    _hfss_mesh_refinement_spec,
    _hfss_quantity_string,
    _hfss_scalar_expression,
)


class _Object:
    def __init__(self, name: str):
        self.name = name
        self.material_name = "vacuum"


class _Modeler:
    def __init__(self):
        self.objects: dict[str, _Object] = {}
        self.calls: list[tuple[str, dict]] = []

    @property
    def object_names(self):
        return list(self.objects)

    def __getitem__(self, name):
        return self.objects[name]

    def _create(self, command, kwargs):
        self.calls.append((command, dict(kwargs)))
        obj = _Object(kwargs["name"])
        self.objects[obj.name] = obj
        return obj

    def create_box(self, **kwargs):
        return self._create("create_box", kwargs)

    def create_sphere(self, **kwargs):
        return self._create("create_sphere", kwargs)

    def create_cylinder(self, **kwargs):
        return self._create("create_cylinder", kwargs)

    def create_rectangle(self, **kwargs):
        return self._create("create_rectangle", kwargs)

    def scale(self, assignment, **kwargs):
        self.calls.append(("scale", {"assignment": list(assignment), **kwargs}))
        return True

    def rotate(self, assignment, **kwargs):
        self.calls.append(("rotate", {"assignment": list(assignment), **kwargs}))
        return True

    def move(self, assignment, vector):
        self.calls.append(("move", {"assignment": list(assignment), "vector": list(vector)}))
        return True

    def unite(self, assignment, **kwargs):
        names = list(assignment)
        self.calls.append(("unite", {"assignment": names, **kwargs}))
        self.objects.pop(names[1], None)
        return names[0]

    def subtract(self, blank_list, tool_list, **kwargs):
        self.calls.append(
            ("subtract", {"blank_list": blank_list, "tool_list": tool_list, **kwargs})
        )
        if not kwargs.get("keep_originals", True):
            self.objects.pop(str(tool_list), None)
        return True

    def intersect(self, assignment, **kwargs):
        names = list(assignment)
        self.calls.append(("intersect", {"assignment": names, **kwargs}))
        self.objects.pop(names[1], None)
        return names[0]


class _Property:
    def __init__(self, value=0.0):
        self.value = value


class _Material:
    def __init__(self, name):
        self.name = name
        self.permittivity = _Property(1.0)
        self.permeability = _Property(1.0)
        self.conductivity = _Property(0.0)
        self.dielectric_loss_tangent = _Property(0.0)
        self.update_calls = 0

    def update(self):
        self.update_calls += 1
        return True


class _Materials:
    def __init__(self):
        self.by_name: dict[str, _Material] = {}

    def exists_material(self, name):
        return self.by_name.get(name, False)

    def add_material(self, name):
        material = _Material(name)
        self.by_name[name] = material
        return material


class _Hfss:
    def __init__(self):
        self.modeler = _Modeler()
        self.materials = _Materials()
        self.odefinition_manager = types.SimpleNamespace(GetProjectMaterialNames=lambda: list(self.materials.by_name))
        def native_data(name):
            material = self.materials.by_name[name]
            return ['NAME:'+name, *[item for prop in ('permittivity','permeability','conductivity','dielectric_loss_tangent')
                                   for item in (prop+':=', getattr(material, prop).value)]]
        self.omaterial_manager = types.SimpleNamespace(GetData=native_data)
        self.assignments: list[tuple[str, str]] = []

    def assign_material(self, assignment, material):
        name = getattr(assignment, "name", str(assignment))
        if name in self.modeler.objects:
            self.modeler.objects[name].material_name = material
        self.assignments.append((name, material))
        return True


class HfssGeometryMaterialContractsTest(unittest.TestCase):
    def setUp(self):
        self.tmp_root = REPO_ROOT / "tmp" / "test_hfss_geometry_material_contracts"
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)
        self.tmp_root.mkdir(parents=True)
        source = render_hfss_pyaedt_script()
        self.namespace = {"__name__": "__hfss_contract_test__", "__file__": str(self.tmp_root / "run_hfss.py")}
        exec(compile(source, self.namespace["__file__"], "exec"), self.namespace)

    def tearDown(self):
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)

    @staticmethod
    def _frame(frame_id, parent=None, *, translation=None, rotation=None, scale=None):
        return {
            "id": frame_id,
            "parent": parent,
            "transform": {
                "translation": translation or [0.0, 0.0, 0.0],
                "rotation": {"kind": "euler_xyz", "value": rotation or [0.0, 0.0, 0.0]},
                "scale": scale or [1.0, 1.0, 1.0],
            },
        }

    @classmethod
    def _simir(cls):
        return {
            "schema": "metaclaw.simir/0.1",
            "metadata": {"id": "hfss_geometry_material_contract"},
            "units": {"length": "mm"},
            "frames": [cls._frame("world")],
            "materials": [],
            "nodes": [],
            "relations": [],
            "boundaries": [],
            "excitations": [],
            "studies": [
                {
                    "id": "setup",
                    "kind": "fem_frequency_domain",
                    "target_nodes": [],
                    "frequency": {"value": 10.0, "unit": "GHz"},
                    "outputs": [],
                }
            ],
        }

    def test_nested_transform_contract_and_pyaedt_call_order_are_exact(self):
        simir = self._simir()
        simir["frames"].extend(
            [
                self._frame(
                    "parent",
                    "world",
                    translation=[10.0, 0.0, 0.0],
                    rotation=[0.0, 0.0, 90.0],
                    scale=[2.0, 1.0, 1.0],
                ),
                self._frame(
                    "child",
                    "parent",
                    translation=[1.0, 2.0, 3.0],
                    rotation=[30.0, 20.0, 10.0],
                    scale=[1.0, 2.0, 1.0],
                ),
            ]
        )
        simir["nodes"] = [
            {
                "id": "part",
                "kind": "object",
                "frame": "child",
                "geometry": {"kind": "box", "parameters": {"size": [2.0, 4.0, 6.0]}},
                "material_slots": [],
            }
        ]
        payload = self.namespace["transform_validation_payload"](simir)
        self.assertTrue(payload["valid"])
        operations = payload["transform_contracts"][0]["operations"]
        self.assertEqual(
            [(item["operation"], item.get("axis"), item["frame_id"]) for item in operations],
            [
                ("scale", None, "child"),
                ("rotate", "X", "child"),
                ("rotate", "Y", "child"),
                ("rotate", "Z", "child"),
                ("move", None, "child"),
                ("scale", None, "parent"),
                ("rotate", "Z", "parent"),
                ("move", None, "parent"),
            ],
        )
        hfss = _Hfss()
        obj = hfss.modeler.create_box(origin=["-1mm", "-2mm", "-3mm"], sizes=["2mm", "4mm", "6mm"], name="part")
        trace = self.namespace["apply_transform_operations"](hfss, obj, operations, "mm")
        self.assertEqual([item[0] for item in hfss.modeler.calls[1:]], ["scale", "rotate", "rotate", "rotate", "move", "scale", "rotate", "move"])
        self.assertTrue(all(item["return_value"] is True for item in trace))

    def test_nonpositive_scale_and_nonidentity_quaternion_fail_closed(self):
        simir = self._simir()
        simir["frames"][0]["transform"]["scale"] = [1.0, 0.0, 1.0]
        simir["nodes"] = [{"id": "part", "kind": "object", "frame": "world", "geometry": {"kind": "box", "parameters": {"size": [1, 1, 1]}}, "material_slots": []}]
        payload = self.namespace["transform_validation_payload"](simir)
        self.assertFalse(payload["valid"])
        self.assertIn("greater than zero", payload["invalid_nodes"][0]["reason"])

        quaternion = copy.deepcopy(simir)
        quaternion["frames"][0]["transform"]["scale"] = [1.0, 1.0, 1.0]
        quaternion["frames"][0]["transform"]["rotation"] = {
            "kind": "quaternion",
            "value": [0.0, 0.0, 0.70710678, 0.70710678],
        }
        assessment = HfssPyaedtAdapter().assess(quaternion)
        self.assertFalse(assessment.compatible)
        self.assertIn("hfss_transform_not_lowerable", {loss.code for loss in assessment.losses})

    def test_union_subtract_intersect_execute_in_declared_order(self):
        simir = self._simir()
        for node_id in ("a", "b", "c", "d"):
            simir["nodes"].append(
                {"id": node_id, "kind": "object", "frame": "world", "geometry": {"kind": "box", "parameters": {"size": [1, 1, 1]}}, "material_slots": []}
            )
        simir["relations"] = [
            {"id": "u", "kind": "boolean_union", "source": "b", "target": "a", "properties": {"keep_originals": False}},
            {"id": "s", "kind": "boolean_subtract", "source": "c", "target": "a", "properties": {"keep_originals": False}},
            {"id": "i", "kind": "boolean_intersect", "source": "d", "target": "a", "properties": {"keep_originals": False}},
        ]
        payload = self.namespace["boolean_relation_validation_payload"](simir)
        self.assertTrue(payload["valid"])
        hfss = _Hfss()
        objects = {}
        for node_id in ("a", "b", "c", "d"):
            objects[node_id] = hfss.modeler.create_box(origin=[], sizes=[], name=node_id)
        trace = self.namespace["apply_boolean_relations"](hfss, simir, objects)
        self.assertEqual([item["operation"] for item in trace], ["unite", "subtract", "intersect"])
        self.assertEqual([item[0] for item in hfss.modeler.calls[-3:]], ["unite", "subtract", "intersect"])
        self.assertEqual(set(objects), {"a"})

    def test_consumed_boolean_operand_and_mixed_dimension_are_blocked(self):
        simir = self._simir()
        simir["nodes"] = [
            {"id": "a", "kind": "object", "frame": "world", "geometry": {"kind": "box", "parameters": {"size": [1, 1, 1]}}, "material_slots": []},
            {"id": "b", "kind": "object", "frame": "world", "geometry": {"kind": "box", "parameters": {"size": [1, 1, 1]}}, "material_slots": []},
            {"id": "sheet", "kind": "object", "frame": "world", "geometry": {"kind": "plane", "parameters": {"orientation": "XY", "size": [1, 1]}}, "material_slots": []},
        ]
        simir["relations"] = [
            {"id": "first", "kind": "boolean_union", "source": "b", "target": "a"},
            {"id": "reused", "kind": "boolean_subtract", "source": "b", "target": "a"},
            {"id": "mixed", "kind": "boolean_intersect", "source": "sheet", "target": "a"},
        ]
        payload = self.namespace["boolean_relation_validation_payload"](simir)
        self.assertFalse(payload["valid"])
        reasons = " ".join(item["reason"] for item in payload["invalid_relations"])
        self.assertIn("consumed", reasons)
        self.assertIn("same dimensionality", reasons)
        assessment = HfssPyaedtAdapter().assess(simir)
        self.assertIn("hfss_boolean_relation_not_lowerable", {loss.code for loss in assessment.losses})

    def test_constant_dielectric_definition_is_set_updated_and_read_back(self):
        material = {
            "id": "dielectric",
            "name": "dielectric",
            "domains": {
                "em": {
                    "relative_permittivity": {"kind": "constant", "value": 2.57},
                    "relative_permeability": {"kind": "constant", "value": 1.0},
                    "conductivity": {"kind": "constant", "value": 0.1, "unit": "S/m"},
                    "loss_tangent": {"kind": "constant", "value": 0.002},
                }
            },
            "provenance": [],
        }
        hfss = _Hfss()
        native_name, evidence = self.namespace["ensure_material"](hfss, material, {})
        self.assertEqual(native_name, "dielectric")
        self.assertTrue(evidence["verified"])
        self.assertEqual(
            evidence["readback"],
            {
                "permittivity": {"expression": 2.57, "evaluated": 2.57},
                "permeability": {"expression": 1.0, "evaluated": 1.0},
                "conductivity": {"expression": 0.1, "evaluated": 0.1},
                "dielectric_loss_tangent": {
                    "expression": 0.002,
                    "evaluated": 0.002,
                },
            },
        )
        self.assertEqual(hfss.materials.by_name["dielectric"].update_calls, 1)

    def test_dispersive_tensor_nonfinite_and_wrong_unit_materials_block(self):
        for key, payload in (
            ("relative_permittivity", {"kind": "table", "value": [[1, 2]]}),
            ("relative_permittivity", {"kind": "constant", "value": [2.0, 2.1, 2.2]}),
            ("relative_permittivity", {"kind": "constant", "value": float("nan")}),
            ("conductivity", {"kind": "constant", "value": 1.0, "unit": "S/cm"}),
        ):
            simir = self._simir()
            simir["materials"] = [{"id": "bad", "name": "bad", "domains": {"em": {key: payload}}, "provenance": []}]
            simir["nodes"] = [{"id": "part", "kind": "object", "frame": "world", "geometry": {"kind": "box", "parameters": {"size": [1, 1, 1]}}, "material_slots": [{"slot": "body", "material_id": "bad"}]}]
            assessment = HfssPyaedtAdapter().assess(simir)
            self.assertFalse(assessment.compatible)
            self.assertIn("hfss_material_definition_not_lowerable", {loss.code for loss in assessment.losses})

    def test_shell_core_box_uses_exact_offsets_and_preserves_inner_body(self):
        simir = self._simir()
        simir["materials"] = [
            {"id": "shell", "name": "shell", "domains": {"em": {"relative_permittivity": {"kind": "constant", "value": 2.4}}}, "provenance": []},
            {"id": "inside", "name": "inside", "domains": {"em": {"relative_permittivity": {"kind": "constant", "value": 1.0}}}, "provenance": []},
        ]
        node = {
            "id": "package",
            "kind": "object",
            "frame": "world",
            "geometry": {"kind": "box", "parameters": {"size": [10.0, 8.0, 6.0]}},
            "material_slots": [
                {"slot": "shell", "material_id": "shell", "thickness": {"value": 1.0, "unit": "mm"}},
                {"slot": "inside_medium", "material_id": "inside"},
            ],
        }
        simir["nodes"] = [node]
        refs = self.namespace["material_reference_validation_payload"](simir)
        self.assertTrue(refs["valid"])
        hfss = _Hfss()
        objects = self.namespace["create_box"](
            hfss, node, {"world": simir["frames"][0]}, {item["id"]: item for item in simir["materials"]}, "mm", {}
        )
        self.assertEqual([item.name for item in objects], ["package", "package__core"])
        create_calls = [call for call in hfss.modeler.calls if call[0] == "create_box"]
        self.assertEqual(create_calls[1][1]["sizes"], ["8.0mm", "6.0mm", "4.0mm"])
        subtract = [call for call in hfss.modeler.calls if call[0] == "subtract"][0]
        self.assertTrue(subtract[1]["keep_originals"])
        self.assertEqual(set(hfss.modeler.object_names), {"package", "package__core"})

    def test_translate_manifest_retains_deterministic_no_launch_contracts(self):
        fixture = json.loads((REPO_ROOT / "src" / "agents" / "ir" / "fixtures" / "object_patch.simir.json").read_text(encoding="utf-8"))
        first = self.tmp_root / "first"
        second = self.tmp_root / "second"
        self.assertTrue(HfssPyaedtAdapter().translate(copy.deepcopy(fixture), first).success)
        self.assertTrue(HfssPyaedtAdapter().translate(copy.deepcopy(fixture), second).success)
        first_manifest = native_data.loads((first / "hfss_manifest.yaml").read_text(encoding="utf-8"))
        second_manifest = native_data.loads((second / "hfss_manifest.yaml").read_text(encoding="utf-8"))
        self.assertEqual(first_manifest["geometry_contract"], second_manifest["geometry_contract"])
        self.assertEqual(first_manifest["material_contract"], second_manifest["material_contract"])
        self.assertEqual(first_manifest["geometry_contract"]["schema"], "metaclaw.hfss_no_launch_geometry_contract/1.0")
        self.assertEqual(first_manifest["material_contract"]["schema"], "metaclaw.hfss_no_launch_material_contract/1.0")

    def test_numeric_literals_roundtrip_without_adapter_runner_drift(self):
        for value, dimension, unit in (
            (0.1896054, "length", "mm"),
            (0.014220405, "length", "mm"),
            (0.00592516875, "length", "mm"),
            (-0.0898027, "length", "mm"),
            (3.003932697, "frequency", "GHz"),
            (123.45678901234567, "angle", "deg"),
            (1.234567890123456e-15, "power", "W"),
        ):
            with self.subTest(value=value, unit=unit):
                adapter_expression = _hfss_scalar_expression(
                    {}, value, dimension=dimension, literal_unit=unit
                )
                runner_expression = self.namespace["scalar_expression"](
                    {}, value, dimension, unit
                )
                self.assertEqual(adapter_expression, runner_expression)
                self.assertEqual(float(runner_expression[:-len(unit)]), value)
                quantity = {"value": value, "unit": unit}
                adapter_quantity = _hfss_quantity_string(quantity, allow_empty=False)
                runner_quantity = self.namespace["hfss_quantity_string"](quantity)
                self.assertEqual(adapter_quantity, runner_quantity)
                self.assertEqual(float(runner_quantity[:-len(unit)]), value)

    def test_design_parameter_initial_value_retains_source_precision(self):
        simir = {
            "parameters": [{
                "id": "width", "dimension": "length", "unit": "mm",
                "value": 0.1896054, "backend_names": {"hfss": "width"},
            }]
        }
        adapter = _hfss_parameter_contract(simir)
        runner = self.namespace["parameter_contract_validation_payload"](simir)
        self.assertTrue(runner["valid"])
        adapter_declaration = adapter["declarations"][0]
        runner_declaration = runner["contract"]["declarations"][0]
        self.assertEqual(adapter_declaration, runner_declaration)
        self.assertEqual(float(adapter_declaration["initial_expression"][:-2]), 0.1896054)
        reference = {"parameter_id": "width"}
        self.assertEqual(
            self.namespace["scalar_expression"](simir, reference, "length", "mm"),
            "width",
        )

    def test_native_primitive_arguments_preserve_submillimeter_dimensions(self):
        hfss = _Hfss()
        simir = self._simir()
        sizes = [0.1896054, 0.012110203, 0.00592516875]
        box = {
            "id": "precise_ground", "kind": "object", "frame": "world",
            "geometry": {"kind": "box", "parameters": {"size": sizes}},
            "material_slots": [],
        }
        self.namespace["create_box"](hfss, box, {}, {}, "mm", simir)
        box_arguments = hfss.modeler.calls[-1][1]
        self.assertEqual([float(value[:-2]) for value in box_arguments["sizes"]], sizes)
        # Six significant digits produced +/-0.0948025, which exceeded the
        # unchanged native geometry tolerance for the requested +/-0.0948027.
        self.assertEqual(float(box_arguments["sizes"][0][:-2]) / 2, 0.0948027)
        plane_sizes = [0.014220405, 0.01]
        plane = {
            "id": "precise_port", "kind": "object", "frame": "world",
            "geometry": {"kind": "plane", "parameters": {"orientation": "ZX", "size": plane_sizes}},
            "material_slots": [],
        }
        self.namespace["create_plane"](hfss, plane, {}, {}, "mm", simir)
        plane_arguments = hfss.modeler.calls[-1][1]
        self.assertEqual([float(value[:-2]) for value in plane_arguments["sizes"]], plane_sizes)

    def test_imported_cad_mesh_refinement_keeps_every_registered_body(self):
        simir = self._simir()
        node = {"id": "cad", "geometry": {"kind": "imported_asset", "asset": {}}, "material_slots": []}
        simir["nodes"] = [node]
        study = simir["studies"][0]
        refinement = {"id": "cad_resolution", "target": "cad", "max_cell_size": {"value": 0.1896054, "unit": "mm"},
                      "inside_selection": False, "maximum_elements": None}
        study["mesh"] = {"local_refinements": [refinement]}
        for asset_format, names in (("step", ["solid_a", "solid_b"]), ("stl", ["mesh_sheet"])):
            with self.subTest(asset_format=asset_format):
                node["geometry"]["asset"] = {"format": asset_format, "path": "cad." + asset_format,
                                                "import_options": {"length_unit": "mm"}}
                adapter = _hfss_mesh_refinement_spec(study, refinement, simir, 0)
                runner = self.namespace["mesh_refinement_spec"](study, refinement, simir, 0, "mm")
                self.assertIsNotNone(runner)
                self.assertEqual(runner, {key: adapter[key] for key in runner})
                self.assertEqual(self.namespace["mesh_refinement_errors"](simir), [])
                calls = []
                def assign_length_mesh(**kwargs):
                    calls.append(kwargs)
                    return types.SimpleNamespace(name=kwargs["name"])
                hfss = types.SimpleNamespace(mesh=types.SimpleNamespace(assign_length_mesh=assign_length_mesh))
                assignment = [types.SimpleNamespace(name=name) for name in names]
                applied = self.namespace["apply_length_mesh_refinements"](hfss, simir, "mm", {"cad": assignment})
                self.assertEqual(calls, [{"assignment": names, "inside_selection": False,
                                         "maximum_length": "0.1896054mm", "maximum_elements": None,
                                         "name": "cad_resolution"}])
                self.assertEqual(applied[0]["assignment_names"], names)
        node["geometry"]["kind"] = "mesh"
        self.assertIsNone(self.namespace["mesh_refinement_spec"](study, refinement, simir, 0, "mm"))

    def test_imported_sheet_empty_material_requires_unassigned_source_sheet(self):
        simir = self._simir()
        node = {"id": "cad", "geometry": {"kind": "imported_asset", "asset": {"format": "step", "path": "sheet.step"},
                                            "expected_imported_object_count": 1,
                                            "expected_imported_object_types": ["sheet"]}, "material_slots": []}
        simir["nodes"] = [node]
        body = types.SimpleNamespace(name="cad_sheet", id=17, object_type="Sheet", material_name="",
                                     bounding_box=[0, 0, 0, 1, 1, 0], solve_inside=False)
        class Modeler:
            model_units = "mm"
            object_names = ["cad_sheet"]
            def __getitem__(self, name):
                if name != "cad_sheet":
                    raise KeyError(name)
                return body
        hfss = types.SimpleNamespace(modeler=Modeler())
        verify = self.namespace["verify_imported_cad_body_readback"]
        for actual in ("", "vacuum"):
            body.material_name = actual
            result = verify(hfss, node, simir, "mm", "cad_sheet")
            self.assertTrue(result["accepted"])
            self.assertEqual(result["bodies"][0]["material"], actual)
            self.assertEqual(result["bodies"][0]["material_readback_rule"], "empty_or_vacuum_for_source_unassigned_sheet")
        for actual in ("copper", "pec"):
            with self.subTest(unrequested_material=actual):
                body.material_name = actual
                with self.assertRaisesRegex(RuntimeError, "material readback"):
                    verify(hfss, node, simir, "mm", "cad_sheet")
        simir["materials"] = [{"id": "specified_vacuum", "backend_names": {"hfss": "vacuum"},
                               "domains": {"em": {"relative_permittivity": {"kind": "constant", "value": 1.0}}}}]
        node["material_slots"] = [{"material_id": "specified_vacuum", "slot": "body"}]
        body.material_name = ""
        with self.assertRaisesRegex(RuntimeError, "material readback"):
            verify(hfss, node, simir, "mm", "cad_sheet")
        body.material_name = "vacuum"
        result = verify(hfss, node, simir, "mm", "cad_sheet")
        self.assertEqual(result["bodies"][0]["material_readback_rule"], "exact_expected_material")
        node["material_slots"] = []
        node["geometry"]["expected_imported_object_types"] = ["solid"]
        body.object_type = "Solid"
        body.material_name = ""
        with self.assertRaisesRegex(RuntimeError, "material readback"):
            verify(hfss, node, simir, "mm", "cad_sheet")
        body.material_name = "vacuum"
        self.assertTrue(verify(hfss, node, simir, "mm", "cad_sheet")["accepted"])

    def test_construction_backend_loads_and_caches_without_importing_pyaedt(self):
        from adapters.hfss_construction.backend import load_backend
        original_import = builtins.__import__
        def guarded_import(name, *args, **kwargs):
            if name == "pyaedt" or name.startswith("pyaedt.") or name == "ansys" or name.startswith("ansys."):
                raise AssertionError("Construction backend loading must not import Desktop/PyAEDT")
            return original_import(name, *args, **kwargs)
        load_backend.cache_clear()
        try:
            with mock.patch("builtins.__import__", side_effect=guarded_import):
                backend = load_backend()
                self.assertIs(load_backend(), backend)
            self.assertTrue(callable(backend.create_imported_cad))
            self.assertTrue(callable(backend.mesh_refinement_spec))
            self.assertNotIn("Hfss", vars(backend))
            self.assertNotIn("Desktop", vars(backend))
        finally:
            load_backend.cache_clear()

    def test_modal_lumped_port_installed_pyaedt_adds_model_units_once(self):
        try:
            from ansys.aedt.core.hfss import Hfss
        except ImportError:
            self.skipTest("Installed PyAEDT is required for this API compatibility capture")
        # Calling the undecorated vendor method on a capture object never creates
        # an Hfss instance or touches Desktop. It executes the installed API body.
        vendor_method = inspect.unwrap(Hfss._create_lumped_driven)
        simir = self._simir()
        simir["studies"][0]["solver_hints"] = {"hfss_solution_type": "modal"}
        simir["nodes"] = [
            {"id": "port_sheet", "frame": "world", "geometry": {"kind": "plane", "parameters": {"orientation": "ZX", "size": [0.014220405, 0.01]}}, "material_slots": []},
            {"id": "ground", "frame": "world", "geometry": {"kind": "box", "parameters": {"size": [1, 1, 1]}}, "material_slots": []},
            {"id": "feed", "frame": "world", "geometry": {"kind": "box", "parameters": {"size": [1, 1, 1]}}, "material_slots": []},
        ]
        line = [[0.0, 0.0, -0.0071102025], [0.0, 0.0, 0.0071102025]]
        simir["excitations"] = [{
            "id": "precise_port", "kind": "lumped_port", "frame": "world",
            "target_node": "port_sheet", "frequency": {"value": 10.0, "unit": "GHz"},
            "waveform": {"integration_line": {"start": line[0], "end": line[1]},
                         "signal_node": "feed", "reference_node": "ground", "impedance": 50.0,
                         "renormalize": True, "deembed": False},
        }]
        sheet = types.SimpleNamespace(name="port_sheet", id=41, object_type="Sheet", faces=[types.SimpleNamespace(id=141)])

        class CaptureModeler:
            model_units = "mm"
            object_names = ["port_sheet"]
            def __getitem__(self, name):
                if name != "port_sheet":
                    raise KeyError(name)
                return sheet
            def convert_to_selections(self, assignment, return_list):
                return [assignment] if isinstance(assignment, str) else assignment

        hfss = types.SimpleNamespace(solution_type="Modal", modeler=CaptureModeler(), boundaries=[])
        captured = {}
        def boundary(name, props, kind):
            result = types.SimpleNamespace(name=name, type=kind, props=props)
            hfss.boundaries.append(result)
            return result
        hfss._create_boundary = boundary
        def lumped_port(**kwargs):
            captured.update(kwargs)
            return vendor_method(hfss, kwargs["assignment"], *kwargs["integration_line"], kwargs["impedance"], kwargs["name"], kwargs["renormalize"], kwargs["deembed"])
        hfss.lumped_port = lumped_port
        hfss.oboundary = types.SimpleNamespace(GetExcitations=lambda: ["precise_port", "Lumped Port"])
        frames = {frame["id"]: frame for frame in simir["frames"]}
        records = self.namespace["create_lumped_port_excitations"](hfss, simir, frames, "mm", {"port_sheet": sheet})
        self.assertTrue(records[0]["readback_verified"])
        self.assertEqual(captured["integration_line"], line)
        self.assertTrue(all(isinstance(value, float) for point in captured["integration_line"] for value in point))
        native_line = hfss.boundaries[0].props["Modes"]["Mode1"]["IntLine"]
        for field, source_point in (("Start", line[0]), ("End", line[1])):
            for actual, expected in zip(native_line[field], source_point):
                self.assertTrue(actual.endswith("mm"))
                self.assertNotIn("mmmm", actual)
                self.assertEqual(float(actual[:-2]), expected)
        planned = self.namespace["source_boundary_lowering_validation_payload"](simir)
        source_call = next(item for item in planned["source_lowering_contracts"] if item["command"] == "hfss.lumped_port")
        self.assertEqual(source_call["call_kwargs"]["integration_line"], line)


if __name__ == "__main__":
    unittest.main()
