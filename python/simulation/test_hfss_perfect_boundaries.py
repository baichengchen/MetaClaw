from __future__ import annotations

import copy
import json
import sys
import types
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adapters import AdapterLossSeverity  # noqa: E402
from adapters.hfss_adapter import HfssPyaedtAdapter, render_hfss_pyaedt_script  # noqa: E402
from simir.validate import validate_simir  # noqa: E402


class _FakeFace:
    def __init__(self, face_id: int, center: list[float]):
        self.id = face_id
        self.center = center


class _FakeNativeObject:
    def __init__(self, faces: list[_FakeFace]):
        self.faces = faces


class _FakeModeler:
    def __init__(self, faces: list[_FakeFace]):
        self.native_object = _FakeNativeObject(faces)

    def __getitem__(self, name: str) -> _FakeNativeObject:
        if name != "ground":
            raise KeyError(name)
        return self.native_object


class _FakeHfss:
    def __init__(self, faces: list[_FakeFace], *, symmetry_parity: bool | None = None):
        self.modeler = _FakeModeler(faces)
        self.symmetry_parity = symmetry_parity
        self.perfect_h_calls: list[dict[str, object]] = []
        self.symmetry_calls: list[dict[str, object]] = []

    def assign_perfect_h(self, **kwargs):
        self.perfect_h_calls.append(dict(kwargs))
        assignment_key = (
            "Objects"
            if all(isinstance(item, str) for item in kwargs["assignment"])
            else "Faces"
        )
        return types.SimpleNamespace(
            name=kwargs["name"],
            type="Perfect H",
            props={assignment_key: list(kwargs["assignment"])},
        )

    def assign_perfect_e(self, **_kwargs):
        raise AssertionError("PMC lowering must not call assign_perfect_e")

    def assign_symmetry(self, **kwargs):
        self.symmetry_calls.append(dict(kwargs))
        parity = kwargs["is_perfect_e"] if self.symmetry_parity is None else self.symmetry_parity
        return types.SimpleNamespace(
            name=kwargs["name"],
            type="Symmetry",
            props={"Faces": list(kwargs["assignment"]), "IsPerfectE": parity},
        )


class HfssPerfectBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        path = REPO_ROOT / "src" / "agents" / "ir" / "canonical" / "millimirror.simir.json"
        self.baseline = json.loads(path.read_text(encoding="utf-8"))
        self.boundary_index = next(
            index
            for index, boundary in enumerate(self.baseline["boundaries"])
            if boundary["id"] == "boundary_pec_z_min"
        )
        self.faces = [
            _FakeFace(1, [-1.25, 0.0, 0.0075]),
            _FakeFace(2, [1.25, 0.0, 0.0075]),
            _FakeFace(3, [0.0, -1.25, 0.0075]),
            _FakeFace(4, [0.0, 1.25, 0.0075]),
            _FakeFace(5, [0.0, 0.0, 0.0]),
            _FakeFace(6, [0.0, 0.0, 0.015]),
        ]

    @staticmethod
    def _runner_namespace() -> dict[str, object]:
        source = render_hfss_pyaedt_script()
        namespace: dict[str, object] = {
            "__name__": "__hfss_perfect_boundary_test__",
            "__file__": "run_hfss.py",
        }
        exec(compile(source, "run_hfss.py", "exec"), namespace)
        return namespace

    def _pmc_scene(self, *, application: str = "boundary") -> dict[str, object]:
        simir = copy.deepcopy(self.baseline)
        boundary = simir["boundaries"][self.boundary_index]
        boundary["id"] = "boundary_pmc_z_min"
        boundary["kind"] = "pmc"
        boundary["properties"] = {"side": "z_min"}
        if application != "boundary":
            boundary["properties"]["application"] = application
        return simir

    def _pmc_exterior_scene(self) -> dict[str, object]:
        simir = copy.deepcopy(self.baseline)
        boundary = simir["boundaries"][self.boundary_index]
        boundary.update(
            {
                "id": "boundary_pmc_exterior",
                "kind": "pmc",
                "properties": {
                    "selection": "exterior_faces_except_ports",
                    "exclude_nodes": ["port_low", "port_high"],
                },
            }
        )
        for frame_id, z_value in (("frame_port_low", 0.0), ("frame_port_high", 0.015)):
            simir["frames"].append(
                {
                    "id": frame_id,
                    "parent": "world",
                    "transform": {
                        "translation": [0.0, 0.0, z_value],
                        "rotation": {"kind": "euler_xyz", "value": [0.0, 0.0, 0.0]},
                        "scale": [1.0, 1.0, 1.0],
                    },
                }
            )
        for node_id, frame_id in (("port_low", "frame_port_low"), ("port_high", "frame_port_high")):
            simir["nodes"].append(
                {
                    "id": node_id,
                    "kind": "object",
                    "label": node_id,
                    "semantic_tags": ["port_aperture"],
                    "frame": frame_id,
                    "geometry": {
                        "kind": "plane",
                        "parameters": {"orientation": "XY", "size": [2.5, 2.5]},
                    },
                    "material_slots": [],
                }
            )
        return simir

    def _pmc_object_scene(self) -> dict[str, object]:
        simir = copy.deepcopy(self.baseline)
        boundary = simir["boundaries"][self.boundary_index]
        boundary.update(
            {
                "id": "boundary_pmc_sheet",
                "kind": "pmc",
                "target": "node_pmc_sheet",
                "properties": {"assignment": "object"},
            }
        )
        simir["frames"].append(
            {
                "id": "frame_pmc_sheet",
                "parent": "world",
                "transform": {
                    "translation": [0.0, 0.0, 1.0],
                    "rotation": {"kind": "euler_xyz", "value": [0.0, 0.0, 0.0]},
                    "scale": [1.0, 1.0, 1.0],
                },
            }
        )
        simir["nodes"].append(
            {
                "id": "node_pmc_sheet",
                "kind": "object",
                "label": "PMC sheet",
                "semantic_tags": ["perfect_magnetic_sheet"],
                "frame": "frame_pmc_sheet",
                "geometry": {
                    "kind": "plane",
                    "parameters": {"orientation": "XY", "size": [1.0, 1.0]},
                },
                "material_slots": [],
            }
        )
        return simir

    def test_schema_and_semantics_accept_closed_pec_pmc_selectors(self) -> None:
        self.assertEqual(validate_simir(self.baseline), [])
        self.assertEqual(validate_simir(self._pmc_scene()), [])
        self.assertEqual(validate_simir(self._pmc_scene(application="symmetry_plane")), [])

    def test_schema_and_semantics_reject_ambiguous_options_and_targets(self) -> None:
        cases: dict[str, dict[str, object]] = {}

        extra_option = self._pmc_scene()
        extra_option["boundaries"][self.boundary_index]["properties"]["roughness"] = 0.0
        cases["unsupported_option"] = extra_option

        missing_target = self._pmc_scene()
        missing_target["boundaries"][self.boundary_index]["target"] = "node_missing"
        cases["missing_target"] = missing_target

        domain_target = self._pmc_scene()
        domain_target["boundaries"][self.boundary_index]["target"] = "domain"
        cases["non_node_target"] = domain_target

        ambiguous_selector = self._pmc_scene()
        ambiguous_selector["boundaries"][self.boundary_index]["properties"] = {
            "side": "z_min",
            "assignment": "object",
        }
        cases["ambiguous_selector"] = ambiguous_selector

        for label, simir in cases.items():
            with self.subTest(case=label):
                errors = validate_simir(simir)
                self.assertTrue(errors)
                assessment = HfssPyaedtAdapter().assess(simir)
                self.assertFalse(assessment.compatible)
                self.assertIn("invalid_simir", {loss.code for loss in assessment.losses})

    def test_no_launch_preflight_contracts_distinguish_perfect_h_and_symmetry(self) -> None:
        namespace = self._runner_namespace()

        pmc = self._pmc_scene()
        assessment = HfssPyaedtAdapter().assess(pmc)
        self.assertTrue(assessment.compatible)
        self.assertIn(
            "hfss_targeted_pmc_side_auto_boundary",
            {loss.code for loss in assessment.losses},
        )
        payload = namespace["source_boundary_lowering_validation_payload"](pmc)
        item = next(
            boundary
            for boundary in payload["boundaries"]
            if boundary["boundary_id"] == "boundary_pmc_z_min"
        )
        contract = item["lowering_contract"]
        self.assertTrue(payload["valid"])
        self.assertEqual(item["lowering"], "targeted_pmc_box_side")
        self.assertEqual(contract["command"], "hfss.assign_perfect_h")
        self.assertEqual(contract["hfss_boundary_type"], "Perfect H")
        self.assertEqual(
            set(contract["call_kwargs"]),
            {"assignment", "name"},
        )
        api_payload = namespace["perfect_boundary_api_validation_payload"](
            type("CompleteHfssApi", (), {"assign_perfect_h": lambda self: None}),
            payload,
        )
        self.assertTrue(api_payload["valid"])
        self.assertEqual(api_payload["required_commands"], ["hfss.assign_perfect_h"])
        missing_api = namespace["perfect_boundary_api_validation_payload"](
            type("MissingHfssApi", (), {}),
            payload,
        )
        self.assertFalse(missing_api["valid"])
        self.assertEqual(missing_api["missing_methods"], ["assign_perfect_h"])

        symmetry = self._pmc_scene(application="symmetry_plane")
        assessment = HfssPyaedtAdapter().assess(symmetry)
        self.assertTrue(assessment.compatible)
        self.assertIn(
            "hfss_targeted_pmc_symmetry_side_auto_boundary",
            {loss.code for loss in assessment.losses},
        )
        payload = namespace["source_boundary_lowering_validation_payload"](symmetry)
        item = next(
            boundary
            for boundary in payload["boundaries"]
            if boundary["boundary_id"] == "boundary_pmc_z_min"
        )
        contract = item["lowering_contract"]
        self.assertTrue(payload["valid"])
        self.assertEqual(item["lowering"], "targeted_pmc_symmetry_box_side")
        self.assertEqual(contract["command"], "hfss.assign_symmetry")
        self.assertFalse(contract["call_kwargs"]["is_perfect_e"])
        self.assertIn("IsPerfectE parity", contract["readback"])
        missing_api = namespace["perfect_boundary_api_validation_payload"](
            type("MissingSymmetryApi", (), {"assign_perfect_h": lambda self: None}),
            payload,
        )
        self.assertFalse(missing_api["valid"])
        self.assertEqual(missing_api["missing_methods"], ["assign_symmetry"])

    def test_perfect_h_and_magnetic_symmetry_api_calls_require_exact_readback(self) -> None:
        namespace = self._runner_namespace()
        frames = {frame["id"]: frame for frame in self.baseline["frames"]}
        objects_by_node_id = {"node_ground": types.SimpleNamespace(name="ground")}

        pmc = self._pmc_scene()
        fake_hfss = _FakeHfss(self.faces)
        evidence = namespace["create_targeted_pmc_side_boundaries"](
            fake_hfss,
            pmc,
            frames,
            "mm",
            objects_by_node_id,
        )
        self.assertEqual(len(evidence), 1)
        self.assertEqual(
            fake_hfss.perfect_h_calls,
            [{"assignment": [5], "name": "boundary_pmc_z_min"}],
        )
        self.assertEqual(evidence[0]["hfss_boundary_type"], "Perfect H")
        self.assertEqual(evidence[0]["native_boundary_type"], "Perfect H")
        self.assertTrue(evidence[0]["readback_verified"])

        class WrongBoundaryTypeHfss(_FakeHfss):
            def assign_perfect_h(self, **kwargs):
                created = super().assign_perfect_h(**kwargs)
                created.type = "Perfect E"
                return created

        with self.assertRaisesRegex(RuntimeError, "boundary type readback"):
            namespace["create_targeted_pmc_side_boundaries"](
                WrongBoundaryTypeHfss(self.faces),
                pmc,
                frames,
                "mm",
                objects_by_node_id,
            )

        symmetry = self._pmc_scene(application="symmetry_plane")
        fake_hfss = _FakeHfss(self.faces)
        evidence = namespace["create_targeted_pmc_side_boundaries"](
            fake_hfss,
            symmetry,
            frames,
            "mm",
            objects_by_node_id,
        )
        self.assertEqual(len(evidence), 1)
        self.assertEqual(
            fake_hfss.symmetry_calls,
            [
                {
                    "assignment": [5],
                    "name": "boundary_pmc_z_min",
                    "is_perfect_e": False,
                }
            ],
        )
        self.assertEqual(evidence[0]["hfss_boundary_type"], "Symmetry")

        with self.assertRaisesRegex(RuntimeError, "IsPerfectE readback"):
            namespace["create_targeted_pmc_side_boundaries"](
                _FakeHfss(self.faces, symmetry_parity=True),
                symmetry,
                frames,
                "mm",
                objects_by_node_id,
            )

    def test_exterior_and_sheet_perfect_h_have_no_launch_contracts_and_api_calls(self) -> None:
        namespace = self._runner_namespace()

        exterior = self._pmc_exterior_scene()
        self.assertEqual(validate_simir(exterior), [])
        self.assertTrue(HfssPyaedtAdapter().assess(exterior).compatible)
        payload = namespace["source_boundary_lowering_validation_payload"](exterior)
        item = next(
            boundary
            for boundary in payload["boundaries"]
            if boundary["boundary_id"] == "boundary_pmc_exterior"
        )
        self.assertEqual(item["lowering"], "exterior_pmc_except_ports")
        self.assertEqual(item["lowering_contract"]["command"], "hfss.assign_perfect_h")

        frames = {frame["id"]: frame for frame in exterior["frames"]}
        fake_hfss = _FakeHfss(self.faces)
        evidence = namespace["create_exterior_pmc_boundaries"](
            fake_hfss,
            exterior,
            frames,
            "mm",
            {"node_ground": types.SimpleNamespace(name="ground")},
        )
        self.assertEqual(len(evidence), 1)
        self.assertEqual(fake_hfss.perfect_h_calls[0]["assignment"], [1, 2, 3, 4])
        self.assertEqual(evidence[0]["excluded_port_face_ids"], [5, 6])

        sheet = self._pmc_object_scene()
        self.assertEqual(validate_simir(sheet), [])
        self.assertTrue(HfssPyaedtAdapter().assess(sheet).compatible)
        payload = namespace["source_boundary_lowering_validation_payload"](sheet)
        item = next(
            boundary
            for boundary in payload["boundaries"]
            if boundary["boundary_id"] == "boundary_pmc_sheet"
        )
        self.assertEqual(item["lowering"], "targeted_pmc_sheet_objects")
        self.assertEqual(item["lowering_contract"]["command"], "hfss.assign_perfect_h")

        native_sheet = types.SimpleNamespace(
            name="pmc_sheet",
            id=17,
            object_type="Sheet",
        )

        class SheetModeler:
            def __getitem__(self, name):
                if name != "pmc_sheet":
                    raise KeyError(name)
                return native_sheet

        fake_hfss = _FakeHfss([])
        fake_hfss.modeler = SheetModeler()
        evidence = namespace["create_targeted_pmc_object_boundaries"](
            fake_hfss,
            sheet,
            {"node_pmc_sheet": types.SimpleNamespace(name="pmc_sheet")},
        )
        self.assertEqual(len(evidence), 1)
        self.assertEqual(fake_hfss.perfect_h_calls[0]["assignment"], ["pmc_sheet"])
        self.assertEqual(evidence[0]["native_objects"][0]["object_id"], 17)

    def test_symmetry_is_fail_closed_for_terminal_solution_type(self) -> None:
        simir = self._pmc_scene(application="symmetry_plane")
        simir["studies"][0].setdefault("solver_hints", {})["hfss_solution_type"] = "terminal"

        assessment = HfssPyaedtAdapter().assess(simir)
        manual = [
            loss
            for loss in assessment.losses
            if loss.simir_path == f"boundaries[{self.boundary_index}]"
            and loss.code == "hfss_boundary_manual_review"
        ]
        self.assertFalse(assessment.compatible)
        self.assertEqual(len(manual), 1)
        self.assertEqual(manual[0].severity, AdapterLossSeverity.ERROR)

        namespace = self._runner_namespace()
        payload = namespace["source_boundary_lowering_validation_payload"](simir)
        self.assertFalse(payload["valid"])
        self.assertEqual(
            [item["boundary_id"] for item in payload["invalid_boundaries"]],
            ["boundary_pmc_z_min"],
        )


if __name__ == "__main__":
    unittest.main()
