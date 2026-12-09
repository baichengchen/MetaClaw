from __future__ import annotations

import copy
import hashlib
from metaclaw_core.yaml_io import loads as yaml_loads
from metaclaw_core.canonical_yaml import canonical_data_sha256
import sys
from pathlib import Path

import pytest


SIMULATION_DIR = Path(__file__).resolve().parent
if str(SIMULATION_DIR) not in sys.path:
    sys.path.insert(0, str(SIMULATION_DIR))

from modules.comsol_project_builder import (  # noqa: E402
    COMSOL_PROJECT_BINDING,
    COMSOL_PROJECT_SCHEMA_VERSION,
    COMSOL_PROJECT_TARGET_VERSION,
    COMSOL_RF_API_EVIDENCE,
    normalize_comsol_project_payload,
    render_comsol_project_java,
    write_comsol_project_java,
)


def _payload() -> dict[str, object]:
    return {
        "schema_version": COMSOL_PROJECT_SCHEMA_VERSION,
        "model": {"label": "Canonical RF Geometry", "length_unit": "mm"},
        "parameters": [
            {
                "name": "freq",
                "expression": "60[GHz]",
                "role": "simulation",
                "description": "RF frequency",
            },
            {
                "name": "L",
                "expression": "12[mm]",
                "role": "geometry",
                "description": "Block length",
            },
            {
                "name": "epsr",
                "expression": "2.57",
                "role": "material",
                "description": "Relative permittivity",
            },
        ],
        "geometry": {
            "nodes": [
                {
                    "id": "body",
                    "kind": "block",
                    "label": "Body",
                    "size": ["L", "8[mm]", "2[mm]"],
                    "position": ["-L/2", "-4[mm]", "0"],
                    "base": "corner",
                },
                {
                    "id": "moved",
                    "kind": "translate",
                    "input": "body",
                    "vector": ["1[mm]", "2[mm]", "0"],
                },
                {
                    "id": "rotated",
                    "kind": "rotate",
                    "input": "moved",
                    "axis": ["0", "0", "1"],
                    "angle": "15[deg]",
                    "center": ["0", "0", "0"],
                },
                {
                    "id": "scaled",
                    "kind": "scale",
                    "input": "rotated",
                    "factors": ["1", "1.1", "0.9"],
                    "center": ["0", "0", "0"],
                },
                {
                    "id": "hole",
                    "kind": "sphere",
                    "radius": "1[mm]",
                    "position": ["0", "0", "1[mm]"],
                },
                {
                    "id": "carved",
                    "kind": "subtract",
                    "base": "scaled",
                    "tools": ["hole"],
                    "keep_interior_boundaries": False,
                },
                {
                    "id": "post",
                    "kind": "cylinder",
                    "radius": "0.5[mm]",
                    "height": "2[mm]",
                    "position": ["0", "0", "0"],
                    "axis": ["0", "0", "1"],
                },
                {
                    "id": "joined",
                    "kind": "union",
                    "inputs": ["carved", "post"],
                    "keep_interior_boundaries": False,
                },
                {
                    "id": "mask",
                    "kind": "sphere",
                    "radius": "20[mm]",
                    "position": ["0", "0", "0"],
                },
                {
                    "id": "finalsolid",
                    "kind": "intersect",
                    "inputs": ["joined", "mask"],
                    "keep_interior_boundaries": False,
                },
            ],
            "outputs": ["finalsolid"],
        },
        "materials": [
            {
                "id": "substrate",
                "label": "Isotropic dielectric",
                "selection": "finalsolid",
                "relative_permittivity": "epsr",
                "relative_permeability": "1",
                "electric_conductivity": "0[S/m]",
            }
        ],
        "simulation": {
            "kind": "frequency_domain",
            "study_tag": "std1",
            "step_tag": "freqstep",
            "label": "Frequency Domain Scaffold",
            "frequency_expression": "freq",
            "run": False,
        },
    }


def _rf_payload() -> dict[str, object]:
    return {
        "schema_version": COMSOL_PROJECT_SCHEMA_VERSION,
        "model": {"label": "Canonical RF Plane Wave", "length_unit": "mm"},
        "parameters": [
            {
                "name": "freq",
                "expression": "60[GHz]",
                "role": "simulation",
                "description": "RF frequency",
            }
        ],
        "geometry": {
            "nodes": [
                {
                    "id": "object",
                    "kind": "sphere",
                    "radius": "5[mm]",
                },
                {
                    "id": "object_void",
                    "kind": "sphere",
                    "radius": "5[mm]",
                },
                {
                    "id": "air_outer",
                    "kind": "sphere",
                    "radius": "30[mm]",
                },
                {
                    "id": "air",
                    "kind": "subtract",
                    "base": "air_outer",
                    "tools": ["object_void"],
                    "keep_interior_boundaries": True,
                },
                {
                    "id": "pml_outer",
                    "kind": "sphere",
                    "radius": "40[mm]",
                },
                {
                    "id": "pml_inner",
                    "kind": "sphere",
                    "radius": "30[mm]",
                },
                {
                    "id": "pml",
                    "kind": "subtract",
                    "base": "pml_outer",
                    "tools": ["pml_inner"],
                    "keep_interior_boundaries": True,
                },
            ],
            "outputs": ["object", "air", "pml"],
        },
        "materials": [
            {
                "id": "object_material",
                "selection": "object",
                "relative_permittivity": "2.57",
                "relative_permeability": "1",
                "electric_conductivity": "0[S/m]",
            },
            {
                "id": "air_vacuum",
                "selection": "air",
                "relative_permittivity": "1",
                "relative_permeability": "1",
                "electric_conductivity": "0[S/m]",
            },
            {
                "id": "pml_vacuum",
                "selection": "pml",
                "relative_permittivity": "1",
                "relative_permeability": "1",
                "electric_conductivity": "0[S/m]",
            },
        ],
        "simulation": {
            "kind": "frequency_domain",
            "study_tag": "std1",
            "step_tag": "freq",
            "frequency_expression": "freq",
            "run": False,
        },
        "rf": {
            "physics_tag": "emw",
            "source": {
                "id": "incident",
                "kind": "plane_wave",
                "amplitude_expression": "1[V/m]",
                "propagation_direction": [1.0, 0.0, 0.0],
                "polarization_direction": [0.0, 0.0, 1.0],
                "phase_origin": [0.0, 0.0, 0.0],
                "background_material": "air_vacuum",
            },
            "boundaries": [
                {"id": "pec1", "kind": "pec", "selection": "object"},
                {
                    "id": "pml1",
                    "kind": "pml",
                    "selection": "pml",
                    "scaling": "spherical",
                },
            ],
            "far_field_domain": {
                "id": "ffd1",
                "selection": "air",
                "calculation_tag": "ffc1",
                "variable_name": "Efar",
            },
            "mesh": {
                "tag": "mesh1",
                "kind": "free_tetrahedral",
                "maximum_element_size": "c_const/freq/6",
                "minimum_element_size": "c_const/freq/60",
                "run": False,
            },
            "monitors": [
                {
                    "id": "nf1",
                    "kind": "near_field_cartesian",
                    "origin": [-10.0, -10.0, -10.0],
                    "spacing": [1.0, 1.0, 1.0],
                    "counts": [21, 21, 21],
                    "quantities": ["electric_field", "magnetic_field"],
                    "coordinate_system": "global_cartesian",
                    "complex_representation": "real_imag_columns",
                    "outside_domain": "error",
                    "artifact_name": "near_field.csv",
                },
                {
                    "id": "ff1",
                    "kind": "far_field_angular",
                    "theta_deg": {"start": 0.0, "stop": 180.0, "step": 5.0},
                    "phi_deg": {"start": 0.0, "stop": 355.0, "step": 5.0},
                    "quantity": "electric_field_complex",
                    "normalization": "none",
                    "coordinate_system": "global_spherical_theta_from_positive_z",
                    "complex_representation": "real_imag_columns",
                    "artifact_name": "far_field.csv",
                },
            ],
        },
    }


def test_normalize_is_deterministic_typed_and_nonmutating() -> None:
    payload = _payload()
    original = copy.deepcopy(payload)

    first = normalize_comsol_project_payload(payload)
    second = normalize_comsol_project_payload(copy.deepcopy(payload))

    assert payload == original
    assert first.canonical_yaml == second.canonical_yaml
    assert first.payload_sha256 == second.payload_sha256
    assert (
        first.payload_sha256
        == canonical_data_sha256({"format": COMSOL_PROJECT_BINDING, "payload": first.canonical_payload}, "comsol-project")
    )
    assert first.canonical_payload["target_comsol_version"] == "6.2.0.290"
    assert [item["name"] for item in first.canonical_payload["parameters"]] == [
        "L",
        "epsr",
        "freq",
    ]
    assert first.output_ids == ("finalsolid",)
    assert first.selection_tags == {"finalsolid": "geom1_finalsolid_dom"}
    assert first.face_selection_tags == {}


def test_named_face_selections_emit_exact_dimension_cardinality_owner_and_coverage_gates(
    tmp_path: Path,
) -> None:
    payload = _rf_payload()
    payload["geometry"]["selections"] = [  # type: ignore[index]
        {
            "id": "sel_object_faces",
            "label": "Object boundary faces",
            "kind": "all_boundary_faces",
            "scope": "geometry",
            "entity_dimension": 2,
            "expected_cardinality": 1,
            "owner_outputs": ["object"],
        },
        {
            "id": "sel_domain_exterior",
            "label": "Computational-domain exterior",
            "kind": "all_boundary_faces",
            "scope": "computational_domain",
            "entity_dimension": 2,
            "expected_cardinality": 1,
        },
    ]
    payload["rf"]["boundaries"] = [  # type: ignore[index]
        {"id": "pec1", "kind": "pec", "selection": "sel_object_faces"},
        {
            "id": "sctr1",
            "kind": "radiation",
            "selection": "sel_domain_exterior",
            "wave_type": "plane_wave",
            "order": "first",
        },
        {
            "id": "pml1",
            "kind": "pml",
            "selection": "pml",
            "scaling": "spherical",
        },
    ]

    source, contract, _ = render_comsol_project_java(
        payload, output_directory=tmp_path
    )
    selections = {
        selection["id"]: selection
        for selection in contract.canonical_payload["geometry"]["selections"]
    }
    assert contract.face_selection_tags == {
        "sel_domain_exterior": "sel_domain_exterior",
        "sel_object_faces": "sel_object_faces",
    }
    assert selections["sel_object_faces"]["owner_selection_tags"] == [
        "geom1_object_bnd"
    ]
    assert selections["sel_object_faces"]["require_owner_coverage"] is True
    assert selections["sel_domain_exterior"]["owner_selection_tags"] == [
        "geom1_air_bnd",
        "geom1_object_bnd",
        "geom1_pml_bnd",
    ]
    assert selections["sel_domain_exterior"]["require_owner_coverage"] is False

    assert 'selection().create("sel_object_faces", "Union")' in source
    assert 'selection("sel_object_faces").set("entitydim", "2")' in source
    assert 'selection("sel_object_faces").set("input", new String[] {"geom1_object_bnd"})' in source
    assert 'selection().create("sel_domain_exterior")' in source
    assert 'selection("sel_domain_exterior").geom("geom1", 3, 2, new String[] {"exterior"})' in source
    assert 'selection("sel_domain_exterior").all()' in source
    assert "model.selection(tag).dim() != 2" in source
    assert "model.selection(tag).entities(2)" in source
    assert "Named face selection cardinality mismatch" in source
    assert "all_boundary_faces does not cover every declared owner boundary" in source
    assert "requireDisjointFaceSelections" in source
    assert 'feature("pec1").selection().named("sel_object_faces")' in source
    assert 'feature("sctr1").selection().named("sel_domain_exterior")' in source


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (
            lambda selection: selection.update({"kind": "axis_extremum"}),
            "must be 'all_boundary_faces'",
        ),
        (
            lambda selection: selection.update({"entity_dimension": 3}),
            "entity_dimension must be exactly 2",
        ),
        (
            lambda selection: selection.update({"owner_outputs": ["air_outer"]}),
            "terminal geometry outputs",
        ),
        (
            lambda selection: selection.update(
                {"scope": "computational_domain", "owner_outputs": ["object"]}
            ),
            "must be omitted for a computational-domain selection",
        ),
    ],
)
def test_named_face_selection_contract_fails_closed(
    mutator: object,
    message: str,
) -> None:
    payload = _rf_payload()
    selection = {
        "id": "sel_object_faces",
        "kind": "all_boundary_faces",
        "scope": "geometry",
        "entity_dimension": 2,
        "expected_cardinality": 1,
        "owner_outputs": ["object"],
    }
    mutator(selection)  # type: ignore[operator]
    payload["geometry"]["selections"] = [selection]  # type: ignore[index]
    with pytest.raises(ValueError, match=message):
        normalize_comsol_project_payload(payload)


def test_render_covers_all_advertised_geometry_and_material_operations(
    tmp_path: Path,
) -> None:
    source, contract, paths = render_comsol_project_java(
        _payload(), output_directory=tmp_path
    )

    for feature_type in (
        "Block",
        "Sphere",
        "Cylinder",
        "Move",
        "Rotate",
        "Scale",
        "Difference",
        "Union",
        "Intersection",
    ):
        assert f'"{feature_type}");' in source
    assert '.feature("moved").set("displ", new String[] {' in source
    assert '.feature("rotated").set("axis", new String[] {' in source
    assert '.feature("rotated").set("rot", "15[deg]")' in source
    assert '.feature("scaled").set("factor", new String[] {' in source
    assert '.feature("carved").selection("input2").set(' in source
    assert '.feature("joined").selection("input").set(' in source
    assert '.feature("finalsolid").selection("input").set(' in source
    assert source.count('.set("selresult", "on")') == 10
    assert source.count('.set("selresultshow", "all")') == 10

    assert '.selection().named("geom1_finalsolid_dom")' in source
    assert '.set("relpermittivity", new String[] {"epsr"})' in source
    assert '.set("relpermeability", new String[] {"1"})' in source
    assert '.set("electricconductivity", new String[] {"0[S/m]"})' in source
    assert (
        'requireDisjointNonemptySelections(model, new String[] {"geom1_finalsolid_dom"})'
        in source
    )

    assert '.create("freqstep", "Frequency")' in source
    assert '.feature("freqstep").set("plist", "freq")' in source
    assert '.study("std1").run(' not in source
    assert '.study("std1").run()' not in source
    assert "model.save(STAGING_MODEL)" in source
    assert "renameTo(target)" in source
    assert "Refusing to overwrite" in source
    assert 'System.getProperty("os.name", "").startsWith("Windows")' in source
    assert "ModelUtil.load" not in source
    assert "INPUT_MODEL" not in source
    assert "comsolbatch" not in source.lower()
    assert f'PAYLOAD_SHA256 = "{contract.payload_sha256}"' in source
    assert f'EXPECTED_COMSOL_VERSION = "{COMSOL_PROJECT_TARGET_VERSION}"' in source
    assert paths["target_mph"] == (tmp_path / "metaclaw_project.mph").resolve()
    assert list(tmp_path.iterdir()) == []


def test_write_emits_hash_bound_manifest_but_no_mph(tmp_path: Path) -> None:
    source_path, manifest_path, contract, paths = write_comsol_project_java(
        _payload(), output_directory=tmp_path
    )

    assert source_path.is_file()
    assert manifest_path.is_file()
    assert not paths["target_mph"].exists()
    assert not paths["staging_mph"].exists()
    manifest = yaml_loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == COMSOL_PROJECT_SCHEMA_VERSION
    assert manifest["target_comsol_version"] == COMSOL_PROJECT_TARGET_VERSION
    assert manifest["payload_sha256"] == contract.payload_sha256
    assert (
        manifest["source_sha256"]
        == hashlib.sha256(source_path.read_bytes()).hexdigest()
    )
    assert manifest["execution_state"] == "not_attempted"
    assert manifest["launch_permitted"] is False
    assert manifest["solver_execution_verified"] is False
    assert manifest["scientific_success"] is False

    # Byte-identical regeneration is safe and deterministic.
    second = write_comsol_project_java(_payload(), output_directory=tmp_path)
    assert second[0].read_bytes() == source_path.read_bytes()
    assert second[1].read_bytes() == manifest_path.read_bytes()


def test_write_refuses_existing_mph_and_changed_generated_source(
    tmp_path: Path,
) -> None:
    source_path, _, _, paths = write_comsol_project_java(
        _payload(), output_directory=tmp_path
    )
    source_path.write_text("operator edit\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="changed generated artifact"):
        write_comsol_project_java(_payload(), output_directory=tmp_path)

    source_path.unlink()
    paths["target_mph"].write_bytes(b"existing model")
    with pytest.raises(FileExistsError, match="existing target/staging MPH"):
        write_comsol_project_java(_payload(), output_directory=tmp_path)


def test_rf_contract_is_typed_hash_bound_and_export_fail_closed() -> None:
    payload = _rf_payload()
    original = copy.deepcopy(payload)
    contract = normalize_comsol_project_payload(payload)
    second = normalize_comsol_project_payload(copy.deepcopy(payload))
    rf = contract.canonical_payload["rf"]

    assert payload == original
    assert contract.canonical_yaml == second.canonical_yaml
    assert contract.payload_sha256 == second.payload_sha256
    assert rf["physics_interface"] == "ElectromagneticWaves"
    assert rf["required_license"] == "RF_Module"
    assert rf["source"]["formulation"] == "scattered_field"
    assert rf["source"]["background_material"] == "air_vacuum"
    assert rf["mesh"]["build_state"] == "not_attempted"
    assert contract.canonical_payload["simulation"]["physics_binding"] == "emw"
    assert contract.canonical_payload["simulation"]["mesh_binding"] == "mesh1"

    monitors = {monitor["id"]: monitor for monitor in rf["monitors"]}
    assert monitors["nf1"]["sample_count"] == 21**3
    assert monitors["nf1"]["frequency_expression"] == "freq"
    assert monitors["nf1"]["coordinate_unit"] == "mm"
    assert monitors["nf1"]["comsol_expressions"]["electric_field"] == [
        "emw.Ex",
        "emw.Ey",
        "emw.Ez",
    ]
    assert monitors["nf1"]["quantity_units"] == {
        "electric_field": "V/m",
        "magnetic_field": "A/m",
    }
    assert (
        monitors["nf1"]["export_lowering_state"]
        == "blocked_unverified_regular_grid_exporter"
    )
    assert monitors["ff1"]["sample_count"] == 37 * 72
    assert monitors["ff1"]["direction_mapping"] == [
        "sin(theta_deg*pi/180)*cos(phi_deg*pi/180)",
        "sin(theta_deg*pi/180)*sin(phi_deg*pi/180)",
        "cos(theta_deg*pi/180)",
    ]
    assert (
        monitors["ff1"]["quantity_unit_state"]
        == "blocked_pending_COMSOL_result_metadata_readback"
    )
    assert (
        monitors["ff1"]["export_lowering_state"]
        == "blocked_unverified_angular_exporter"
    )


def test_rf_render_emits_only_the_evidence_bound_api_surface(tmp_path: Path) -> None:
    source, _, _ = render_comsol_project_java(_rf_payload(), output_directory=tmp_path)

    assert (
        'model.component("comp1").physics().create("emw", '
        '"ElectromagneticWaves", "geom1")' in source
    )
    assert (
        'physics("emw").prop("BackgroundField").set('
        '"SolveFor", "scatteredField")' in source
    )
    assert 'physics("emw").prop("BackgroundField").set("WaveType", "userdef")' in source
    assert "(1[V/m])*(1)*exp(-j*emw.k0*(x))" in source
    assert (
        'physics("emw").feature("pec1").selection().named('
        '"geom1_object_bnd")' in source
    )
    assert 'coordSystem().create("pml1", "PML", "geom1")' in source
    assert 'coordSystem("pml1").selection().named("geom1_pml_dom")' in source
    assert 'coordSystem("pml1").set("ScalingType", "Spherical")' in source
    assert 'physics("emw").create("ffd1", "FarFieldDomain", 3)' in source
    assert 'feature("ffd1").feature("ffc1").set("FarName", "Efar")' in source
    assert 'mesh().create("mesh1", "geom1")' in source
    assert 'mesh("mesh1").create("ftet1", "FreeTet")' in source
    assert 'feature("size").set("hmax", "c_const/freq/6")' in source
    assert '.setSolveFor("/physics/emw", true)' in source
    assert '.feature("freq").mesh("geom1", "mesh1")' in source

    # Export semantics are retained in the manifest only.  Creating a generic
    # Data export here would incorrectly sample mesh vertices for both grids.
    assert ".result().export" not in source
    assert "Grid3D" not in source
    assert '.study("std1").run' not in source
    assert '.mesh("mesh1").run' not in source


def test_radiation_boundary_uses_exact_comsol_scattering_surface(
    tmp_path: Path,
) -> None:
    payload = _rf_payload()
    payload["rf"]["boundaries"] = [  # type: ignore[index]
        {
            "id": "sctr1",
            "kind": "radiation",
            "selection": "air",
            "wave_type": "plane_wave",
            "order": "first",
        },
        {
            "id": "pml1",
            "kind": "pml",
            "selection": "pml",
            "scaling": "spherical",
        },
    ]
    source, _, _ = render_comsol_project_java(payload, output_directory=tmp_path)

    assert 'physics("emw").create("sctr1", "Scattering", 2)' in source
    assert 'feature("sctr1").selection().named("geom1_air_bnd")' in source
    assert 'feature("sctr1").set("WaveType", "PlaneWave")' in source
    assert 'feature("sctr1").set("Order", "FirstOrder")' in source


def test_rf_manifest_never_promotes_source_or_monitor_contracts_to_execution(
    tmp_path: Path,
) -> None:
    source_path, manifest_path, _, paths = write_comsol_project_java(
        _rf_payload(), output_directory=tmp_path
    )
    manifest = yaml_loads(manifest_path.read_text(encoding="utf-8"))

    assert source_path.is_file()
    assert not paths["target_mph"].exists()
    assert manifest["project_source_emitted"] is True
    assert manifest["source_compile_verified"] is False
    assert manifest["native_project_created"] is False
    assert manifest["physics_configuration_emitted"] is True
    assert manifest["physics_runtime_verified"] is False
    assert manifest["selection_configuration_emitted"] is False
    assert manifest["selection_runtime_readback_emitted"] is False
    assert manifest["selection_runtime_verified"] is False
    assert manifest["selection_contracts"] == []
    assert manifest["mesh_built"] is False
    assert manifest["near_field_export_emitted"] is False
    assert manifest["far_field_export_emitted"] is False
    assert manifest["result_semantics_verified"] is False
    assert manifest["scientific_success"] is False
    assert len(manifest["monitor_contracts"]) == 2
    assert (
        "near_field_cartesian_export_requires_verified_regular_grid_exporter"
        in manifest["blocked_capabilities"]
    )
    assert (
        "far_field_angular_export_requires_verified_angular_exporter"
        in manifest["blocked_capabilities"]
    )
    assert manifest["api_evidence"] == COMSOL_RF_API_EVIDENCE


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (
            lambda payload: payload["rf"]["source"].update(  # type: ignore[index]
                {"propagation_direction": [2.0, 0.0, 0.0]}
            ),
            "propagation_direction must be a unit vector",
        ),
        (
            lambda payload: payload["rf"]["source"].update(  # type: ignore[index]
                {"polarization_direction": [1.0, 0.0, 0.0]}
            ),
            "polarization_direction must be orthogonal",
        ),
        (
            lambda payload: payload["rf"]["source"].update(  # type: ignore[index]
                {"background_material": "object_material"}
            ),
            "background_material must be exact vacuum",
        ),
        (
            lambda payload: payload["rf"].update(  # type: ignore[index]
                {"boundaries": [{"id": "pec1", "kind": "pec", "selection": "object"}]}
            ),
            "requires an explicit radiation boundary or PML",
        ),
        (
            lambda payload: payload["rf"]["far_field_domain"].update(  # type: ignore[index]
                {"selection": "pml"}
            ),
            "must be a physical domain, not a PML domain",
        ),
        (
            lambda payload: payload["rf"]["monitors"][0].update(  # type: ignore[index]
                {"counts": [1001, 1001, 2]}
            ),
            "maximum is 1000000",
        ),
        (
            lambda payload: payload["rf"]["monitors"][1].update(  # type: ignore[index]
                {"quantity": "realized_gain_db"}
            ),
            "quantity must be 'electric_field_complex'",
        ),
        (
            lambda payload: payload["rf"]["source"].update(  # type: ignore[index]
                {"kind": "wave_port"}
            ),
            "COMSOL port and arbitrary background-field lowerings are not certified",
        ),
    ],
)
def test_rf_contract_rejects_unsupported_or_ambiguous_semantics(
    mutator: object, message: str
) -> None:
    payload = _rf_payload()
    mutator(payload)  # type: ignore[operator]
    with pytest.raises(ValueError, match=message):
        normalize_comsol_project_payload(payload)


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (
            lambda payload: payload.update({"unknown": True}),
            "unsupported keys: unknown",
        ),
        (
            lambda payload: payload["geometry"]["nodes"][0].update(  # type: ignore[index]
                {"kind": "torus"}
            ),
            "kind 'torus' is unsupported",
        ),
        (
            lambda payload: payload["geometry"]["nodes"][1].update(  # type: ignore[index]
                {"input": "future"}
            ),
            "missing or forward node 'future'",
        ),
        (
            lambda payload: payload["geometry"]["nodes"][4].update(  # type: ignore[index]
                {"radius": ["1", "1", "1"]}
            ),
            "radius must be a string",
        ),
        (
            lambda payload: payload["materials"][0].update(  # type: ignore[index]
                {"relative_permittivity": ["2", "2", "2"]}
            ),
            "relative_permittivity must be a string",
        ),
        (
            lambda payload: payload["materials"][0].update(  # type: ignore[index]
                {"loss_tangent": "0.01"}
            ),
            "unsupported keys: loss_tangent",
        ),
        (
            lambda payload: payload["simulation"].update({"run": True}),  # type: ignore[union-attr]
            "simulation.run must be false",
        ),
        (
            lambda payload: payload["simulation"].update(  # type: ignore[union-attr]
                {"kind": "time_domain"}
            ),
            "simulation.kind must be 'frequency_domain'",
        ),
    ],
)
def test_contract_fails_closed_on_unsupported_or_ambiguous_semantics(
    mutator: object, message: str
) -> None:
    payload = _payload()
    mutator(payload)  # type: ignore[operator]
    with pytest.raises(ValueError, match=message):
        normalize_comsol_project_payload(payload)


def test_contract_rejects_consumed_input_reuse() -> None:
    payload = _payload()
    payload["geometry"]["nodes"][4]["position"] = ["0", "0", "0"]  # type: ignore[index]
    payload["geometry"]["nodes"][5]["base"] = "body"  # type: ignore[index]
    with pytest.raises(ValueError, match="reuses consumed node 'body'"):
        normalize_comsol_project_payload(payload)


def test_contract_requires_exact_terminal_material_coverage() -> None:
    payload = _payload()
    payload["materials"] = []
    with pytest.raises(ValueError, match="materials must assign every"):
        normalize_comsol_project_payload(payload)

    payload = _payload()
    payload["geometry"]["outputs"] = ["joined"]  # type: ignore[index]
    with pytest.raises(ValueError, match="every and only unconsumed terminal"):
        normalize_comsol_project_payload(payload)


def test_scale_accepts_scalar_and_expands_to_three_axes() -> None:
    payload = _payload()
    payload["geometry"]["nodes"][3]["factors"] = "1.25"  # type: ignore[index]
    contract = normalize_comsol_project_payload(payload)
    assert contract.canonical_payload["geometry"]["nodes"][3]["factors"] == [
        "1.25",
        "1.25",
        "1.25",
    ]


def test_java_string_escaping_prevents_source_injection(tmp_path: Path) -> None:
    payload = _payload()
    payload["parameters"][0]["description"] = 'quote " and slash \\ stay data'  # type: ignore[index]
    source, _, _ = render_comsol_project_java(payload, output_directory=tmp_path)
    assert 'quote \\" and slash \\\\ stay data' in source
    assert "public static Model run()" in source


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mph_name": "../escape.mph"}, "safe artifact"),
        ({"mph_name": "model.txt"}, "simple .mph"),
        ({"class_name": "9Bad"}, "Java identifier"),
        ({"class_name": "class"}, "Java identifier"),
    ],
)
def test_render_rejects_unsafe_artifact_or_class_names(
    tmp_path: Path, kwargs: dict[str, str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        render_comsol_project_java(_payload(), output_directory=tmp_path, **kwargs)
