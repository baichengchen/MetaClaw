from __future__ import annotations

import json
from metaclaw_core import yaml_io
import sys
import tomllib
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))


class SimIRSchemaTests(unittest.TestCase):
    def test_simir_schema_is_parseable_and_has_core_primitives(self) -> None:
        schema_path = REPO_ROOT / "src" / "agents" / "ir" / "simir.schema.yaml"
        payload = yaml_io.read_yaml(schema_path)

        self.assertEqual(payload["$schema"], "https://json-schema.org/draft/2020-12/schema")
        self.assertEqual(payload["$defs"]["IntentSpec"]["type"], "object")
        for primitive in [
            "MaterialSpec",
            "ParameterReference",
            "ScalarValue",
            "ParameterSpec",
            "SceneNode",
            "CompositionRelation",
            "ExcitationSpec",
            "BoundaryCondition",
            "StudySpec",
            "MeshPolicy",
            "FarFieldOutputProperties",
            "FarFieldSphereSpec",
            "HfssSourceGroupSpec",
            "HfssSourceGroupSourceSpec",
            "SParameterCsvOutputProperties",
            "AngleRangeSpec",
            "FrequencySweepSpec",
            "AdapterCapabilityReport",
            "AdapterLossReport",
            "ImportedGeometryAsset",
        ]:
            self.assertIn(primitive, payload["$defs"])

    def test_named_parameter_contract_is_closed_and_used_by_quantities_and_transforms(self) -> None:
        schema_path = REPO_ROOT / "src" / "agents" / "ir" / "simir.schema.yaml"
        payload = yaml_io.read_yaml(schema_path)

        self.assertEqual(
            payload["properties"]["parameters"]["items"]["$ref"],
            "#/$defs/ParameterSpec",
        )
        reference = payload["$defs"]["ParameterReference"]
        self.assertEqual(reference["required"], ["parameter_id"])
        self.assertFalse(reference["additionalProperties"])
        parameter = payload["$defs"]["ParameterSpec"]
        self.assertFalse(parameter["additionalProperties"])
        self.assertEqual(
            parameter["properties"]["id"]["pattern"],
            "^[A-Za-z][A-Za-z0-9_]{0,63}$",
        )
        self.assertIn("frequency", parameter["properties"]["dimension"]["enum"])
        scalar = payload["$defs"]["ScalarValue"]["oneOf"]
        self.assertIn({"$ref": "#/$defs/ParameterReference"}, scalar)
        self.assertEqual(
            payload["$defs"]["Quantity"]["properties"]["value"]["$ref"],
            "#/$defs/ScalarValue",
        )
        self.assertEqual(
            payload["$defs"]["Transform"]["properties"]["translation"]["$ref"],
            "#/$defs/Vector3",
        )
        self.assertEqual(
            payload["$defs"]["Vector3"]["items"]["$ref"],
            "#/$defs/ScalarValue",
        )

    def test_imported_geometry_asset_has_portable_closed_contract(self) -> None:
        schema_path = REPO_ROOT / "src" / "agents" / "ir" / "simir.schema.yaml"
        payload = yaml_io.read_yaml(schema_path)
        spec = payload["$defs"]["ImportedGeometryAsset"]
        self.assertEqual(spec["required"], ["path", "format"])
        self.assertFalse(spec["additionalProperties"])
        self.assertIn("step", spec["properties"]["format"]["enum"])
        self.assertEqual(spec["properties"]["import_transform"]["$ref"], "#/$defs/Transform")
        self.assertFalse(spec["properties"]["import_options"]["additionalProperties"])

    def test_minimal_scene_contract_names_required_sections(self) -> None:
        schema_path = REPO_ROOT / "src" / "agents" / "ir" / "simir.schema.yaml"
        payload = yaml_io.read_yaml(schema_path)

        self.assertEqual(payload["properties"]["schema"]["properties"]["name"]["const"], "metaclaw.simir")
        self.assertEqual(payload["properties"]["schema"]["properties"]["version"]["const"], "0.1")
        self.assertEqual(
            payload["required"],
            ["schema", "metadata", "units", "frames", "materials", "nodes", "studies"],
        )

    def test_terminology_solvers_are_recognized_as_planned_adapter_targets(self) -> None:
        schema_path = REPO_ROOT / "src" / "agents" / "ir" / "simir.schema.yaml"
        payload = yaml_io.read_yaml(schema_path)
        preferred_targets = set(
            payload["$defs"]["AdapterPolicy"]["properties"]["preferred_targets"]["items"]["enum"]
        )
        capability_targets = set(payload["$defs"]["AdapterCapabilityReport"]["properties"]["target"]["enum"])
        mapping_dir = HERE / "terminology" / "mappings"
        terminology_solver_ids = {
            tomllib.loads(path.read_text(encoding="utf-8"))["solver"]["id"]
            for path in mapping_dir.glob("*.toml")
            if path.name != "canonical.toml"
        }

        self.assertTrue(terminology_solver_ids)
        self.assertEqual(terminology_solver_ids - preferred_targets, set())
        self.assertEqual(terminology_solver_ids - capability_targets, set())

        from simir.adapter_selection import TARGET_TO_ADAPTER_ID

        self.assertEqual(terminology_solver_ids - set(TARGET_TO_ADAPTER_ID), set())

    def test_far_field_csv_outputs_require_report_contract(self) -> None:
        schema_path = REPO_ROOT / "src" / "agents" / "ir" / "simir.schema.yaml"
        payload = yaml_io.read_yaml(schema_path)
        result_spec = payload["$defs"]["ResultSpec"]

        far_field_rule = result_spec["allOf"][0]
        self.assertEqual(far_field_rule["if"]["properties"]["kind"]["const"], "far_field")
        self.assertEqual(far_field_rule["if"]["properties"]["format"]["const"], "csv")
        self.assertIn("properties", far_field_rule["then"]["required"])
        self.assertEqual(
            far_field_rule["then"]["properties"]["properties"]["$ref"],
            "#/$defs/FarFieldOutputProperties",
        )

        props = payload["$defs"]["FarFieldOutputProperties"]
        self.assertEqual(props["required"], ["expression", "sphere", "report_name"])
        self.assertIn("GainTotal", props["properties"]["expression"]["enum"])
        self.assertEqual(props["properties"]["sphere"]["$ref"], "#/$defs/FarFieldSphereSpec")
        self.assertIn("source_context", props["properties"])
        self.assertIn("source-mode", props["properties"]["source_context"]["description"])
        self.assertIn("source_group", props["properties"])
        source_group = props["properties"]["source_group"]
        self.assertIn("oneOf", source_group)
        self.assertEqual(source_group["oneOf"][1]["$ref"], "#/$defs/HfssSourceGroupSpec")
        self.assertEqual(props["not"]["required"], ["source_context", "source_group"])

        source_group_spec = payload["$defs"]["HfssSourceGroupSpec"]
        self.assertEqual(source_group_spec["required"], ["name", "sources"])
        self.assertEqual(source_group_spec["properties"]["sources"]["minItems"], 1)
        self.assertEqual(
            source_group_spec["properties"]["sources"]["items"]["oneOf"][1]["$ref"],
            "#/$defs/HfssSourceGroupSourceSpec",
        )
        self.assertIn("include_port_post_processing", source_group_spec["properties"])
        self.assertIn("max_available_power", source_group_spec["properties"])
        self.assertIn("use_incident_voltage", source_group_spec["properties"])
        source_spec = payload["$defs"]["HfssSourceGroupSourceSpec"]
        self.assertEqual(
            source_spec["dependentRequired"],
            {
                "phase": ["magnitude"],
                "terminated": ["magnitude"],
                "resistance": ["magnitude", "terminated", "reactance"],
                "reactance": ["magnitude", "terminated", "resistance"],
            },
        )
        self.assertIn("magnitude", source_spec["properties"])
        self.assertIn("phase", source_spec["properties"])
        self.assertIn("terminated", source_spec["properties"])
        self.assertIn("resistance", source_spec["properties"])
        self.assertIn("reactance", source_spec["properties"])
        self.assertEqual(source_spec["properties"]["phase"]["oneOf"][1]["$ref"], "#/$defs/AngleQuantity")

    def test_study_solver_hints_document_hfss_solution_type(self) -> None:
        schema_path = REPO_ROOT / "src" / "agents" / "ir" / "simir.schema.yaml"
        payload = yaml_io.read_yaml(schema_path)
        solver_hints = payload["$defs"]["StudySpec"]["properties"]["solver_hints"]

        self.assertTrue(solver_hints["additionalProperties"])
        self.assertIn("hfss_solution_type", solver_hints["properties"])
        self.assertIn("terminal", solver_hints["properties"]["hfss_solution_type"]["enum"])
        self.assertIn("modal", solver_hints["properties"]["hfss_solution_type"]["enum"])

    def test_study_frequency_sweeps_are_schema_backed(self) -> None:
        schema_path = REPO_ROOT / "src" / "agents" / "ir" / "simir.schema.yaml"
        payload = yaml_io.read_yaml(schema_path)
        study_spec = payload["$defs"]["StudySpec"]
        sweep_spec = payload["$defs"]["FrequencySweepSpec"]

        linear_sweep, discrete_sweep = sweep_spec["oneOf"]
        self.assertEqual(linear_sweep["required"], ["start", "stop", "points"])
        self.assertEqual(linear_sweep["not"], {"required": ["frequencies"]})
        self.assertEqual(discrete_sweep["required"], ["frequencies", "sweep_type"])
        self.assertEqual(discrete_sweep["properties"]["sweep_type"], {"enum": ["Discrete", "Interpolating"]})
        self.assertEqual(discrete_sweep["not"]["anyOf"], [{"required": [name]} for name in ("start", "stop", "points")])
        self.assertIn({"required": ["name"]}, sweep_spec["anyOf"])
        self.assertIn({"required": ["id"]}, sweep_spec["anyOf"])
        self.assertEqual(sweep_spec["properties"]["start"]["$ref"], "#/$defs/Quantity")
        self.assertEqual(sweep_spec["properties"]["stop"]["$ref"], "#/$defs/Quantity")
        self.assertEqual(sweep_spec["properties"]["points"]["minimum"], 2)
        self.assertIn("Interpolating", sweep_spec["properties"]["sweep_type"]["enum"])
        self.assertEqual(study_spec["properties"]["frequency_sweeps"]["items"]["$ref"], "#/$defs/FrequencySweepSpec")
        self.assertEqual(study_spec["properties"]["sweeps"]["items"]["$ref"], "#/$defs/FrequencySweepSpec")

    def test_sparameter_csv_outputs_require_report_contract(self) -> None:
        schema_path = REPO_ROOT / "src" / "agents" / "ir" / "simir.schema.yaml"
        payload = yaml_io.read_yaml(schema_path)
        result_spec = payload["$defs"]["ResultSpec"]

        sparameter_rule = result_spec["allOf"][1]
        self.assertEqual(sparameter_rule["if"]["properties"]["kind"]["const"], "s_parameters")
        self.assertEqual(sparameter_rule["if"]["properties"]["format"]["const"], "csv")
        self.assertIn("properties", sparameter_rule["then"]["required"])
        self.assertEqual(
            sparameter_rule["then"]["properties"]["properties"]["$ref"],
            "#/$defs/SParameterCsvOutputProperties",
        )

        props = payload["$defs"]["SParameterCsvOutputProperties"]
        self.assertEqual(props["required"], ["expression", "report_name"])
        self.assertEqual(props["properties"]["report_category"]["enum"], ["modal_solution", "standard"])
        self.assertEqual(props["properties"]["primary_sweep"]["default"], "Freq")


if __name__ == "__main__":
    unittest.main()
