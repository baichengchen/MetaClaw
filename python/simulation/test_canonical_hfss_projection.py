from __future__ import annotations

import copy
import json
import sys
import unittest

from canonical_hfss_projection import (
    CanonicalHfssProjectionError,
    canonical_v1_jcs_json,
    canonical_v1_sha256,
    hfss_canonical_capability_profile,
    hfss_canonical_projection_constraints,
    project_canonical_v1_to_hfss_simir,
)
from adapters.hfss_adapter import HfssPyaedtAdapter
from simir.validate import validate_simir


UNITS = {
    "length": "mm",
    "frequency": "GHz",
    "angle": "deg",
    "time": "ns",
    "conductivity": "S/m",
    "density": "kg/m^3",
    "electricField": "V/m",
    "impedance": "ohm",
    "power": "W",
}


# Retained original-protocol fixtures explicitly exercise their JCS binding.
# Fresh default gateway/projector coverage is in test_canonical_gateway.py.
from functools import partial as _original_protocol
project_canonical_v1_to_hfss_simir = _original_protocol(project_canonical_v1_to_hfss_simir, binding_format="legacy-jcs-v1")


def scalar(value, unit="1"):
    return {"representation": "scalar", "value": value, "unit": unit}


def base_model(*, far=False):
    monitors = [
        {
            "id": "NearGrid",
            "kind": "near_field",
            "fields": ["E"],
            "components": ["magnitude"],
            "grid": {
                "origin": [-6.0, -5.0, -3.0],
                "spacing": [1.0, 1.0, 1.0],
                "counts": [13, 11, 7],
                "unit": "mm",
            },
            "sampling": {
                "domain": "frequency",
                "frequencies": {"kind": "single", "value": 5.8, "unit": "GHz"},
            },
            "complexRepresentation": "magnitude_phase",
        }
    ]
    outputs = ["near_field_e"]
    if far:
        monitors.append(
            {
                "id": "FarGrid",
                "kind": "far_field",
                "theta": {
                    "kind": "linear",
                    "start": 0.0,
                    "stop": 180.0,
                    "points": 37,
                    "unit": "deg",
                },
                "phi": {
                    "kind": "linear",
                    "start": -180.0,
                    "stop": 180.0,
                    "points": 73,
                    "unit": "deg",
                },
                "frequencies": {
                    "kind": "single",
                    "value": 5.8,
                    "unit": "GHz",
                },
                "polarization": "total",
                "quantity": "realized_gain",
                "normalization": "absolute",
            }
        )
        outputs.append("far_field")
    return {
        "schema": {"name": "metaclaw.canonical_simulation", "version": "1.0"},
        "id": "CanonicalHfssCase",
        "units": copy.deepcopy(UNITS),
        "coordinateSystem": "right_handed_z_up",
        "parameters": [],
        "materials": [
            {
                "id": "Dielectric",
                "name": "Reference dielectric",
                "kind": "dielectric",
                "electromagnetic": {
                    "relativePermittivity": scalar(2.2),
                    "relativePermeability": scalar(1.0),
                    "electricLossTangent": scalar(0.001),
                    "frequencyValidity": {
                        "minimum": 5.0,
                        "maximum": 6.0,
                        "unit": "GHz",
                    },
                },
            }
        ],
        "geometry": [
            {
                "id": "Body",
                "kind": "primitive",
                "definition": {
                    "primitive": "box",
                    "size": [10.0, 8.0, 4.0],
                    "unit": "mm",
                },
                "materialId": "Dielectric",
            },
            {
                "id": "RadiationTop",
                "kind": "primitive",
                "definition": {
                    "primitive": "sheet",
                    "size": [10.0, 8.0],
                    "unit": "mm",
                },
                "transforms": [
                    {
                        "kind": "translate",
                        "vector": [0.0, 0.0, 8.0],
                        "unit": "mm",
                        "basis": "project",
                    }
                ],
            },
        ],
        "excitations": [
            {
                "id": "IncidentWave",
                "kind": "plane_wave",
                "propagationDirection": [0.0, 0.0, -1.0],
                "polarization": [1.0, 0.0, 0.0],
                "amplitude": {"value": 1.0, "unit": "V/m"},
                "phase": {"value": 0.0, "unit": "deg"},
            }
        ],
        "boundaries": [
            {
                "id": "OpenTop",
                "kind": "radiation",
                "targetGeometryIds": ["RadiationTop"],
            }
        ],
        "monitors": monitors,
        "studies": [
            {
                "id": "DrivenStudy",
                "kind": "frequency_domain_em",
                "geometryIds": ["Body", "RadiationTop"],
                "excitationIds": ["IncidentWave"],
                "boundaryIds": ["OpenTop"],
                "monitorIds": [item["id"] for item in monitors],
                "frequencies": {
                    "kind": "single",
                    "value": 5.8,
                    "unit": "GHz",
                },
                "mesh": {
                    "maxElementSize": {"value": 0.5, "unit": "mm"}
                },
                "outputs": outputs,
            }
        ],
    }


def parameterized_model():
    """Exercise every HFSS-preserved direct parameter-reference family.

    All parameter values intentionally resolve to the same nominal scene as
    :func:`base_model`.  This keeps static projection checks meaningful while
    proving that the solver project receives independent design variables
    instead of baked constants.
    """

    model = base_model()

    def ref(parameter_id):
        # Deliberately vary reference spelling to prove case-insensitive lookup
        # while retaining declaration spelling in emitted SimIR.
        return {"parameterId": parameter_id}

    model["parameters"] = [
        {"id": "Width", "dimension": "length", "value": 10.0, "minimum": 1.0},
        {"id": "Depth", "dimension": "length", "value": 8.0},
        {"id": "Height", "dimension": "length", "value": 4.0},
        {"id": "Radius", "dimension": "length", "value": 1.0},
        {"id": "CylinderHeight", "dimension": "length", "value": 2.0},
        {"id": "RadiationZ", "dimension": "length", "value": 8.0},
        {"id": "BodyOffset", "dimension": "length", "value": 0.0},
        {"id": "GridX", "dimension": "length", "value": -6.0},
        {"id": "GridY", "dimension": "length", "value": -5.0},
        {"id": "GridZ", "dimension": "length", "value": -3.0},
        {"id": "GridStep", "dimension": "length", "value": 1.0},
        {"id": "Scale", "dimension": "dimensionless", "value": 1.0},
        {"id": "Rotation", "dimension": "angle", "value": 0.0},
        {
            "id": "Permittivity",
            "dimension": "dimensionless",
            "value": 2.2,
            "description": "Independent dielectric design variable",
        },
        {"id": "Loss", "dimension": "dimensionless", "value": 0.001},
        {"id": "FMin", "dimension": "frequency", "value": 5.0},
        {"id": "FMax", "dimension": "frequency", "value": 6.0},
        {
            "id": "Frequency",
            "dimension": "frequency",
            "value": 5.8,
            "minimum": 5.0,
            "maximum": 6.0,
        },
        {"id": "MeshSize", "dimension": "length", "value": 0.5},
    ]
    model["materials"][0]["electromagnetic"]["relativePermittivity"] = scalar(
        ref("permittivity")
    )
    model["materials"][0]["electromagnetic"]["electricLossTangent"] = scalar(
        ref("LOSS")
    )
    model["materials"][0]["electromagnetic"]["frequencyValidity"] = {
        "minimum": ref("fmin"),
        "maximum": ref("FMAX"),
        "unit": "GHz",
    }

    body = model["geometry"][0]
    body["definition"]["size"] = [ref("width"), ref("DEPTH"), ref("Height")]
    body["transforms"] = [
        {
            "kind": "scale",
            "factors": [ref("scale"), 1.0, 1.0],
            "basis": "project",
            "pivot": [0.0, 0.0, 0.0],
            "pivotUnit": "mm",
        },
        {
            "kind": "rotate_euler",
            "angles": [0.0, 0.0, ref("rotation")],
            "unit": "deg",
            "convention": "extrinsic_xyz",
            "basis": "project",
            "pivot": [0.0, 0.0, 0.0],
            "pivotUnit": "mm",
        },
        {
            "kind": "translate",
            "vector": [ref("bodyoffset"), 0.0, 0.0],
            "unit": "mm",
            "basis": "project",
        },
    ]
    model["geometry"].insert(
        1,
        {
            "id": "InnerSphere",
            "kind": "primitive",
            "definition": {
                "primitive": "sphere",
                "radius": ref("radius"),
                "unit": "mm",
            },
            "materialId": "Dielectric",
        },
    )
    model["geometry"].insert(
        2,
        {
            "id": "InnerCylinder",
            "kind": "primitive",
            "definition": {
                "primitive": "cylinder",
                "radius": ref("RADIUS"),
                "height": ref("cylinderheight"),
                "axis": "z",
                "unit": "mm",
            },
            "materialId": "Dielectric",
        },
    )
    radiation = next(item for item in model["geometry"] if item["id"] == "RadiationTop")
    radiation["definition"]["size"] = [ref("WIDTH"), ref("depth")]
    radiation["transforms"][0]["vector"][2] = ref("radiationz")

    near = model["monitors"][0]
    near["grid"]["origin"] = [ref("gridx"), ref("GRIDY"), ref("GridZ")]
    near["grid"]["spacing"] = [ref("gridstep"), ref("GridStep"), ref("GRIDSTEP")]
    near["sampling"]["frequencies"]["value"] = ref("frequency")
    study = model["studies"][0]
    study["geometryIds"] = ["Body", "InnerSphere", "InnerCylinder", "RadiationTop"]
    study["frequencies"]["value"] = ref("FREQUENCY")
    study["mesh"]["maxElementSize"]["value"] = ref("meshsize")
    return model


def hash_vector_model():
    return {
        "schema": {"name": "metaclaw.canonical_simulation", "version": "1.0"},
        "id": "HashVector",
        "units": copy.deepcopy(UNITS),
        "coordinateSystem": "right_handed_z_up",
        "parameters": [
            {
                "id": "Tiny",
                "dimension": "dimensionless",
                "value": 1e-7,
                "description": "\u00c5ngstr\u00f6m \U0001f600",
            },
            {
                "id": "NegativeZero",
                "dimension": "dimensionless",
                "value": -0.0,
            },
        ],
        "materials": [
            {
                "id": "UnicodeMat",
                "name": "\u00c5ngstr\u00f6m \U0001f600",
                "kind": "dielectric",
                "electromagnetic": {
                    "relativePermittivity": scalar(2.2),
                },
            }
        ],
        "geometry": [
            {
                "id": "HashBox",
                "kind": "primitive",
                "definition": {
                    "primitive": "box",
                    "size": [1, 1, 1],
                    "unit": "mm",
                },
                "materialId": "UnicodeMat",
            }
        ],
        "excitations": [],
        "boundaries": [],
        "monitors": [],
        "studies": [
            {
                "id": "EigenHash",
                "kind": "eigenmode_em",
                "geometryIds": ["HashBox"],
                "excitationIds": [],
                "boundaryIds": [],
                "monitorIds": [],
                "outputs": ["field_profile"],
            }
        ],
    }


class CanonicalHfssProjectionTest(unittest.TestCase):
    def assert_projection_error(self, model, code):
        with self.assertRaises(CanonicalHfssProjectionError) as raised:
            project_canonical_v1_to_hfss_simir(model)
        self.assertIn(code, {item.code for item in raised.exception.issues})

    def test_published_rfc8785_cross_language_hash_vector(self):
        model = hash_vector_model()
        rendered = canonical_v1_jcs_json(model)
        self.assertIn('"value":1e-7', rendered)
        self.assertIn('"id":"NegativeZero","value":0', rendered)
        self.assertIn("\u00c5ngstr\u00f6m \U0001f600", rendered)
        self.assertEqual(
            canonical_v1_sha256(model),
            "34ac9e0f25f97b7c1bc4274d78d98c48ee8e6e99d745ef1cf75f6e2dccf98260",
        )

    def test_capability_profile_exactly_matches_typescript_shape(self):
        profile = hfss_canonical_capability_profile()
        self.assertEqual(profile["target"], "hfss")
        self.assertEqual(
            set(profile),
            {
                "profileVersion",
                "target",
                "canonicalSchemaVersions",
                "projectGeneration",
                "lifecycle",
                "namedParameters",
                "primitives",
                "booleans",
                "keepBooleanOperands",
                "transforms",
                "materials",
                "excitations",
                "boundaries",
                "monitors",
                "studies",
                "outputs",
                "mesh",
            },
        )
        self.assertEqual(
            set(profile["lifecycle"]),
            {
                "deterministicSource",
                "nativeProjectMaterialization",
                "physicsSetup",
                "solverInputGeneration",
                "nativeLaunch",
                "outputParsing",
                "scientificValidation",
            },
        )
        self.assertTrue(profile["transforms"]["rotateAxisAngle"])
        self.assertFalse(profile["transforms"]["arbitraryPivot"])
        self.assertFalse(profile["transforms"]["negativeScale"])
        self.assertTrue(profile["namedParameters"])
        self.assertTrue(profile["excitations"]["planeWaveAmplitudePhase"])
        json.dumps(profile, ensure_ascii=False)
        constraints = hfss_canonical_projection_constraints()
        self.assertEqual(constraints["target"], "hfss")
        json.dumps(constraints, ensure_ascii=False)

    def test_near_field_projection_is_schema_valid_and_hash_bound(self):
        before = set(sys.modules)
        projected = project_canonical_v1_to_hfss_simir(base_model())
        serialized_projection = json.loads(json.dumps(projected, ensure_ascii=False))
        simir = projected.simir
        self.assertEqual(serialized_projection["schema"], "metaclaw.canonical_hfss_projection/1.0")
        self.assertEqual(serialized_projection["canonical_sha256"], projected.canonical_sha256)
        self.assertEqual(serialized_projection["simir"], simir)
        self.assertEqual(validate_simir(simir), [])
        self.assertEqual(
            simir["metadata"]["canonical_binding"]["canonical_sha256"],
            projected.canonical_sha256,
        )
        self.assertFalse(simir["metadata"]["canonical_binding"]["launch_authorized"])
        self.assertEqual(simir["studies"][0]["target_nodes"], ["Body"])
        self.assertIn("RadiationTop", {node["id"] for node in simir["nodes"]})
        self.assertEqual(simir["boundaries"][0]["target"], "RadiationTop")
        self.assertEqual(simir["boundaries"][0]["properties"], {"assignment": "object"})
        self.assertEqual(simir["boundaries"][0]["canonical_nominal_side"], "z_top")
        self.assertEqual(
            simir["boundaries"][0]["canonical_nominal_offset"],
            {"value": 6.0, "unit": "mm"},
        )
        self.assertEqual(projected.adapter_output_plan[0]["quantity"], "ComplexMag_E")
        self.assertEqual(projected.adapter_output_plan[0]["grid_start"], [-6.0, -5.0, -3.0])
        self.assertEqual(projected.adapter_output_plan[0]["grid_stop"], [6.0, 5.0, 3.0])
        self.assertNotIn("ansys.aedt.core", set(sys.modules) - before)

    def test_far_field_projection_preserves_total_realized_gain_grid(self):
        projected = project_canonical_v1_to_hfss_simir(base_model(far=True))
        self.assertEqual(len(projected.adapter_output_plan), 2)
        far = next(
            item
            for item in projected.adapter_output_plan
            if item["kind"] == "far_field_csv"
        )
        self.assertEqual(far["kind"], "far_field_csv")
        self.assertEqual(far["expression"], "RealizedGainTotal")
        self.assertEqual(far["source_context"], "IncidentWave:1")
        self.assertEqual(far["theta"], {"start": 0.0, "stop": 180.0, "step": 5.0, "unit": "deg"})
        self.assertEqual(far["phi"], {"start": -180.0, "stop": 180.0, "step": 5.0, "unit": "deg"})

    def test_boolean_and_ordered_transform_lower_to_consume_once_relations(self):
        model = base_model()
        model["geometry"] = [
            {
                "id": "Base",
                "kind": "primitive",
                "definition": {"primitive": "box", "size": [10.0, 8.0, 4.0], "unit": "mm"},
                "materialId": "Dielectric",
                "constructionOnly": True,
            },
            {
                "id": "Hole",
                "kind": "primitive",
                "definition": {"primitive": "cylinder", "radius": 1.0, "height": 4.0, "axis": "z", "unit": "mm"},
                "constructionOnly": True,
            },
            {
                "id": "Body",
                "kind": "boolean",
                "operation": "subtract",
                "operands": ["Base", "Hole"],
                "materialId": "Dielectric",
                "keepOperands": False,
                "transforms": [
                    {"kind": "translate", "vector": [0.0, 0.0, 1.0], "unit": "mm", "basis": "project"},
                    {"kind": "scale", "factors": [1.0, 1.0, 1.0], "basis": "project", "pivot": [0.0, 0.0, 0.0], "pivotUnit": "mm"},
                ],
            },
            copy.deepcopy(base_model()["geometry"][1]),
        ]
        model["geometry"][3]["transforms"][0]["vector"][2] = 8.0
        model["monitors"][0]["grid"]["origin"] = [-6.0, -5.0, -2.0]
        model["studies"][0]["geometryIds"] = ["Body", "RadiationTop"]
        projected = project_canonical_v1_to_hfss_simir(model)
        simir = projected.simir
        self.assertEqual(
            simir["relations"],
            [
                {
                    "id": "rel_Body_1",
                    "kind": "boolean_subtract",
                    "source": "Hole",
                    "target": "Body",
                    "properties": {"keep_originals": False},
                }
            ],
        )
        self.assertEqual(
            {node["id"] for node in simir["nodes"]},
            {"Body", "Hole", "RadiationTop"},
        )
        body = next(node for node in simir["nodes"] if node["id"] == "Body")
        self.assertEqual(body["material_slots"], [{"slot": "body", "material_id": "Dielectric"}])
        self.assertNotEqual(body["frame"], "world")

    def test_union_boolean_tools_do_not_expand_retained_static_bounds(self):
        model = base_model()
        model["geometry"] = [
            {
                "id": "Base",
                "kind": "primitive",
                "definition": {
                    "primitive": "box",
                    "size": [10.0, 8.0, 4.0],
                    "unit": "mm",
                },
                "constructionOnly": True,
            },
            {
                "id": "Tool",
                "kind": "primitive",
                "definition": {
                    "primitive": "box",
                    "size": [2.0, 2.0, 2.0],
                    "unit": "mm",
                },
                "transforms": [
                    {
                        "kind": "translate",
                        "vector": [6.0, 0.0, 0.0],
                        "unit": "mm",
                        "basis": "project",
                    }
                ],
                "constructionOnly": True,
            },
            {
                "id": "Body",
                "kind": "boolean",
                "operation": "union",
                "operands": ["Base", "Tool"],
                "materialId": "Dielectric",
                "keepOperands": False,
            },
            copy.deepcopy(base_model()["geometry"][1]),
        ]
        model["studies"][0]["geometryIds"] = ["Body", "RadiationTop"]

        projected = project_canonical_v1_to_hfss_simir(model)

        self.assertEqual(projected.adapter_output_plan[0]["grid_start"], [-6.0, -5.0, -3.0])
        self.assertEqual(projected.adapter_output_plan[0]["grid_stop"], [6.0, 5.0, 3.0])
        self.assertEqual(
            projected.simir["boundaries"][0]["canonical_nominal_offset"],
            {"value": 6.0, "unit": "mm"},
        )
        self.assertEqual(projected.simir["relations"][0]["kind"], "boolean_union")

    def test_projection_is_deterministic_under_canonical_order_shuffling(self):
        left = base_model(far=True)
        right = copy.deepcopy(left)
        right["materials"].reverse()
        right["geometry"].reverse()
        right["monitors"].reverse()
        right["studies"][0]["geometryIds"].reverse()
        right["studies"][0]["monitorIds"].reverse()
        right["studies"][0]["outputs"].reverse()
        projected_left = project_canonical_v1_to_hfss_simir(left)
        projected_right = project_canonical_v1_to_hfss_simir(right)
        self.assertEqual(projected_left.canonical_sha256, projected_right.canonical_sha256)
        self.assertEqual(projected_left.simir, projected_right.simir)

    def test_case_insensitive_references_emit_declared_canonical_ids(self):
        model = base_model()
        model["boundaries"][0]["targetGeometryIds"] = ["radiationtop"]
        study = model["studies"][0]
        study["geometryIds"] = ["body", "radiationtop"]
        study["excitationIds"] = ["incidentwave"]
        study["boundaryIds"] = ["opentop"]
        study["monitorIds"] = ["neargrid"]

        projected = project_canonical_v1_to_hfss_simir(model)

        self.assertEqual(projected.simir["studies"][0]["target_nodes"], ["Body"])
        self.assertEqual(projected.simir["excitations"][0]["id"], "IncidentWave")

    def test_finite_conductor_material_is_lowered_without_scalar_loss(self):
        model = base_model()
        model["materials"] = [
            {
                "id": "Copper",
                "name": "Copper",
                "kind": "conductor",
                "electromagnetic": {
                    "relativePermeability": scalar(1.0),
                    "conductivity": scalar(58_000_000.0, "S/m"),
                },
            }
        ]
        model["geometry"][0]["materialId"] = "Copper"

        projected = project_canonical_v1_to_hfss_simir(model)
        material = projected.simir["materials"][0]

        self.assertEqual(material["canonical_kind"], "conductor")
        self.assertEqual(
            material["domains"]["em"]["conductivity"]["value"],
            58_000_000.0,
        )
        self.assertEqual(material["domains"]["em"]["conductivity"]["unit"], "S/m")

    def test_unknown_schema_field_fails_before_adapter(self):
        model = base_model()
        model["geometry"][0]["definition"]["guessed"] = True
        self.assert_projection_error(model, "schema")

    def test_non_json_reference_cycle_fails_with_a_bounded_error(self):
        model = base_model()
        model["cycle"] = model
        self.assert_projection_error(model, "non_json_cycle")

    def test_missing_cross_reference_fails_semantic_validation(self):
        model = base_model()
        model["studies"][0]["geometryIds"][0] = "MissingBody"
        self.assert_projection_error(model, "missing_reference")

    def test_python_trust_boundary_enforces_resolved_scalar_semantics(self):
        missing_parameter = base_model()
        missing_parameter["geometry"][0]["definition"]["size"][0] = {
            "parameterId": "MissingWidth"
        }
        self.assert_projection_error(missing_parameter, "missing_reference")

        missing_validity_parameter = base_model()
        missing_validity_parameter["materials"][0]["electromagnetic"][
            "frequencyValidity"
        ]["minimum"] = {"parameterId": "MissingFrequency"}
        self.assert_projection_error(missing_validity_parameter, "missing_reference")

        nonphysical_geometry = base_model()
        nonphysical_geometry["geometry"][0]["definition"]["size"][0] = 0.0
        self.assert_projection_error(nonphysical_geometry, "range")

        invalid_material_range = base_model()
        invalid_material_range["materials"][0]["electromagnetic"][
            "frequencyValidity"
        ]["maximum"] = 5.7
        self.assert_projection_error(invalid_material_range, "inconsistent")

    def test_study_geometry_and_monitor_semantics_fail_closed(self):
        missing_material = base_model()
        del missing_material["geometry"][0]["materialId"]
        self.assert_projection_error(missing_material, "inconsistent")

        construction_target = base_model()
        construction_target["geometry"][0]["constructionOnly"] = True
        self.assert_projection_error(construction_target, "inconsistent")

        missing_output = base_model()
        missing_output["studies"][0]["outputs"] = ["far_field"]
        self.assert_projection_error(missing_output, "inconsistent")

        nonorthogonal_wave = base_model()
        nonorthogonal_wave["excitations"][0]["propagationDirection"] = [
            1.0,
            0.0,
            0.0,
        ]
        self.assert_projection_error(nonorthogonal_wave, "inconsistent")

    def test_named_parameters_are_preserved_case_insensitively_without_baking(self):
        model = parameterized_model()
        projected = project_canonical_v1_to_hfss_simir(model)
        simir = projected.simir

        self.assertEqual(validate_simir(simir), [])
        self.assertTrue(projected.adapter_assessment["compatible"])
        declarations = {item["id"]: item for item in simir["parameters"]}
        self.assertEqual(declarations["Width"]["unit"], "mm")
        self.assertEqual(declarations["Frequency"]["unit"], "GHz")
        self.assertEqual(declarations["Rotation"]["unit"], "deg")
        self.assertEqual(declarations["Permittivity"]["unit"], "1")
        self.assertEqual(declarations["Width"]["backend_names"]["hfss"], "mc_p_Width")
        self.assertEqual(
            len({item["backend_names"]["hfss"].casefold() for item in simir["parameters"]}),
            len(simir["parameters"]),
        )

        nodes = {item["id"]: item for item in simir["nodes"]}
        self.assertEqual(
            nodes["Body"]["geometry"]["parameters"]["size"],
            [
                {"parameter_id": "Width"},
                {"parameter_id": "Depth"},
                {"parameter_id": "Height"},
            ],
        )
        self.assertEqual(
            nodes["InnerSphere"]["geometry"]["parameters"]["radius"],
            {"parameter_id": "Radius"},
        )
        self.assertEqual(
            nodes["InnerCylinder"]["geometry"]["parameters"],
            {
                "radius": {"parameter_id": "Radius"},
                "height": {"parameter_id": "CylinderHeight"},
                "axis": "z",
            },
        )
        self.assertEqual(
            nodes["RadiationTop"]["geometry"]["parameters"]["size"],
            [{"parameter_id": "Width"}, {"parameter_id": "Depth"}],
        )

        frame_json = json.dumps(simir["frames"], sort_keys=True)
        for parameter_id in ("Scale", "Rotation", "BodyOffset", "RadiationZ"):
            self.assertIn(f'"parameter_id": "{parameter_id}"', frame_json)
        material = simir["materials"][0]
        self.assertEqual(
            material["domains"]["em"]["relative_permittivity"]["value"],
            {"parameter_id": "Permittivity"},
        )
        self.assertEqual(
            material["domains"]["em"]["loss_tangent"]["value"],
            {"parameter_id": "Loss"},
        )
        study = simir["studies"][0]
        self.assertEqual(study["frequency"]["value"], {"parameter_id": "Frequency"})
        self.assertEqual(
            study["mesh"]["local_refinements"][0]["max_cell_size"]["value"],
            {"parameter_id": "MeshSize"},
        )
        canonical_grid = study["outputs"][0]["properties"]["canonical_grid"]
        self.assertEqual(
            canonical_grid["origin"],
            [
                {"parameter_id": "GridX"},
                {"parameter_id": "GridY"},
                {"parameter_id": "GridZ"},
            ],
        )
        self.assertEqual(
            canonical_grid["spacing"],
            [{"parameter_id": "GridStep"}] * 3,
        )
        self.assertEqual(projected.adapter_output_plan[0]["grid_start"], [-6.0, -5.0, -3.0])
        self.assertEqual(projected.adapter_output_plan[0]["grid_stop"], [6.0, 5.0, 3.0])

    def test_named_parameter_hash_and_injection_contracts_fail_closed(self):
        model = parameterized_model()
        projected = project_canonical_v1_to_hfss_simir(model)

        reordered = copy.deepcopy(model)
        reordered["parameters"].reverse()
        self.assertEqual(
            project_canonical_v1_to_hfss_simir(reordered).canonical_sha256,
            projected.canonical_sha256,
        )

        changed = copy.deepcopy(model)
        next(item for item in changed["parameters"] if item["id"] == "Permittivity")[
            "value"
        ] = 2.3
        self.assertNotEqual(
            project_canonical_v1_to_hfss_simir(changed).canonical_sha256,
            projected.canonical_sha256,
        )

        tampered = copy.deepcopy(projected.simir)
        next(item for item in tampered["parameters"] if item["id"] == "Width")[
            "backend_names"
        ]["hfss"] = "Width; os.system('calc')"
        assessment = HfssPyaedtAdapter().assess(tampered)
        self.assertFalse(assessment.compatible)
        self.assertIn(
            "hfss_parameter_contract_invalid", {item.code for item in assessment.losses}
        )

        invalid_id = base_model()
        invalid_id["parameters"] = [
            {"id": "Width;Import", "dimension": "length", "value": 10.0}
        ]
        self.assert_projection_error(invalid_id, "schema")

    def test_named_parameter_dimension_duplicates_and_unsupported_expressions_are_rejected(self):
        wrong_dimension = base_model()
        wrong_dimension["parameters"] = [
            {"id": "Width", "dimension": "length", "value": 10.0}
        ]
        wrong_dimension["materials"][0]["electromagnetic"]["relativePermittivity"] = scalar(
            {"parameterId": "width"}
        )
        self.assert_projection_error(wrong_dimension, "dimension")

        duplicate = base_model()
        duplicate["parameters"] = [
            {"id": "Width", "dimension": "length", "value": 10.0},
            {"id": "width", "dimension": "length", "value": 11.0},
        ]
        self.assert_projection_error(duplicate, "duplicate_id")

        parameterized_pivot = base_model()
        parameterized_pivot["parameters"] = [
            {"id": "Pivot", "dimension": "length", "value": 0.0}
        ]
        parameterized_pivot["geometry"][0]["transforms"] = [
            {
                "kind": "scale",
                "factors": [1.0, 1.0, 1.0],
                "basis": "project",
                "pivot": [{"parameterId": "pivot"}, 0.0, 0.0],
                "pivotUnit": "mm",
            }
        ]
        self.assert_projection_error(
            parameterized_pivot, "unsupported_parameterized_pivot"
        )

        negative_axis = base_model()
        negative_axis["parameters"] = [
            {"id": "Angle", "dimension": "angle", "value": 0.0}
        ]
        negative_axis["geometry"][0]["transforms"] = [
            {
                "kind": "rotate_axis_angle",
                "axis": [0.0, 0.0, -1.0],
                "angle": {"parameterId": "angle"},
                "unit": "deg",
                "basis": "project",
                "pivot": [0.0, 0.0, 0.0],
                "pivotUnit": "mm",
            }
        ]
        self.assert_projection_error(
            negative_axis, "unsupported_parameterized_negative_axis_angle"
        )

        amplitude = base_model()
        amplitude["parameters"] = [
            {"id": "Amplitude", "dimension": "electric_field", "value": 1.0}
        ]
        amplitude["excitations"][0]["amplitude"]["value"] = {
            "parameterId": "amplitude"
        }
        self.assert_projection_error(
            amplitude, "unsupported_parameterized_plane_wave_amplitude"
        )

        angular = base_model(far=True)
        angular["parameters"] = [
            {"id": "ThetaStart", "dimension": "angle", "value": 0.0}
        ]
        angular["monitors"][1]["theta"]["start"] = {
            "parameterId": "thetastart"
        }
        self.assert_projection_error(
            angular, "unsupported_parameterized_angular_grid"
        )

    def test_arbitrary_pivot_and_negative_scale_are_rejected(self):
        pivoted = base_model()
        pivoted["geometry"][0]["transforms"] = [
            {
                "kind": "rotate_axis_angle",
                "axis": [0.0, 0.0, 1.0],
                "angle": 45.0,
                "unit": "deg",
                "basis": "project",
                "pivot": [1.0, 0.0, 0.0],
                "pivotUnit": "mm",
            }
        ]
        self.assert_projection_error(pivoted, "unsupported_pivot")

        reflected = base_model()
        reflected["geometry"][0]["transforms"] = [
            {
                "kind": "scale",
                "factors": [-1.0, 1.0, 1.0],
                "basis": "project",
                "pivot": [0.0, 0.0, 0.0],
                "pivotUnit": "mm",
            }
        ]
        self.assert_projection_error(reflected, "unsupported_negative_scale")

    def test_tensor_material_is_rejected_without_scalarization(self):
        model = base_model()
        model["materials"][0]["electromagnetic"]["relativePermittivity"] = {
            "representation": "tensor",
            "value": [[2.2, 0.0, 0.0], [0.0, 2.2, 0.0], [0.0, 0.0, 2.2]],
            "unit": "1",
        }
        self.assert_projection_error(model, "unsupported_tensor")

    def test_nondefault_plane_wave_amplitude_and_phase_are_rejected(self):
        amplitude = base_model()
        amplitude["excitations"][0]["amplitude"]["value"] = 2.0
        self.assert_projection_error(amplitude, "unsupported_plane_wave_amplitude")
        phase = base_model()
        phase["excitations"][0]["phase"]["value"] = 90.0
        self.assert_projection_error(phase, "unsupported_plane_wave_phase")

    def test_radiation_sheet_and_near_grid_must_match_adapter_geometry(self):
        bad_sheet = base_model()
        bad_sheet["geometry"][1]["definition"]["size"][0] = 9.0
        self.assert_projection_error(bad_sheet, "radiation_extent_mismatch")
        bad_grid = base_model()
        bad_grid["monitors"][0]["grid"]["spacing"][0] = 0.9
        self.assert_projection_error(bad_grid, "unsupported_grid_bounds")

        duplicate_target = base_model()
        duplicate_target["boundaries"].append(
            {
                "id": "OpenTopDuplicate",
                "kind": "radiation",
                "targetGeometryIds": ["RadiationTop"],
            }
        )
        duplicate_target["studies"][0]["boundaryIds"].append(
            "OpenTopDuplicate"
        )
        self.assert_projection_error(duplicate_target, "duplicate_boundary_target")

    def test_monitor_frequency_and_far_semantics_fail_closed(self):
        frequency = base_model()
        frequency["monitors"][0]["sampling"]["frequencies"]["value"] = 5.7
        self.assert_projection_error(frequency, "frequency_mismatch")
        normalized = base_model(far=True)
        normalized["monitors"][1]["normalization"] = "normalized"
        self.assert_projection_error(normalized, "unsupported_far_normalization")

        excessive = base_model(far=True)
        excessive["monitors"][1]["theta"]["points"] = 2000
        excessive["monitors"][1]["phi"]["points"] = 2000
        self.assert_projection_error(excessive, "unsupported_far_grid_size")


if __name__ == "__main__":
    unittest.main()
