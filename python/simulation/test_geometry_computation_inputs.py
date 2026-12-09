"""No-launch UC-001 checks at the draft-to-computation boundary."""

from copy import deepcopy
from unittest.mock import patch

import pytest

from simulation.geometry_ir import prepare_geometry_ir_for_computation, validate_geometry_ir
from simulation.simir.converters import geometry_ir_to_simir
from simulation.simir.material_grounding import MaterialGroundingContext


def design(*shapes):
    return [*shapes, {"op": "frequency", "center_ghz": 77}, {"op": "output", "terms": ["S11"]}]


def box(name="active", **changes):
    return {"op": "box", "name": name, "size": [2, 3, 4], "material": "declared_test_material", "eps_r": 2.55, **changes}


@pytest.fixture(autouse=True)
def no_machine_material_dependency():
    with patch("simulation.simir.converters.load_material_grounding_context",
               return_value=MaterialGroundingContext(store=None)):
        yield


@pytest.mark.parametrize("shape", [
    box("disabled", size=[0, 2, 3]), box("disabled", size=[2, 0, 3]), box("disabled", size=[2, 3, 0]),
    {"op": "cylinder", "name": "disabled", "radius": 0, "height": 3},
    {"op": "cylinder", "name": "disabled", "radius": 2, "height": 0},
    {"op": "sphere", "name": "disabled", "radius": 0},
    {"op": "ring", "name": "disabled", "inner_radius": 2, "outer_radius": 2, "height": 1},
    {"op": "ring", "name": "disabled", "inner_radius": 1, "outer_radius": 2, "height": 0},
    {"op": "ring", "name": "disabled", "inner_radius": 1, "outer_radius": 0, "height": 2},
    {"op": "cone", "name": "disabled", "radius_bottom": 0, "radius_top": 0, "height": 3},
    {"op": "cone", "name": "disabled", "radius_bottom": 1, "radius_top": 2, "height": 0},
    {"op": "torus", "name": "disabled", "major_radius": 2, "minor_radius": 0},
    {"op": "torus", "name": "disabled", "major_radius": 0, "minor_radius": 2},
    {"op": "polygon_extrude", "name": "disabled", "points": [[0, 0], [1, 0], [1, 1]], "height": 0},
])
def test_zero_volume_solids_remain_in_draft_but_leave_no_computation_node(shape):
    shape.update(material=None, eps_r="unfinished")
    ops = design(shape, box())
    original = deepcopy(ops)
    prepared = prepare_geometry_ir_for_computation(ops)
    converted = geometry_ir_to_simir(ops)
    assert ops == original
    assert not prepared.errors
    assert prepared.suppressed_names == ["disabled"]
    assert any("zero-volume solid omitted" in warning for warning in converted.warnings)
    assert converted.success, converted.errors
    assert [node["label"] for node in converted.simir["nodes"]] == ["active"]
    assert converted.simir["studies"][0]["target_nodes"] == ["node_active"]


def test_zero_thickness_ground_is_an_actual_sheet_not_an_epsilon_thick_solid():
    ops = design(box("disabled", size=[0, 1, 1]), {
        "op": "ground_plane", "name": "ground", "size": [5, 6], "thickness": 0,
        "material": "declared_metal", "sigma_S_m": 5.8e7,
    }, {"op": "boundary", "z_min": "pec"})
    converted = geometry_ir_to_simir(ops)
    assert converted.success, converted.errors
    assert len(converted.simir["nodes"]) == 1
    ground = converted.simir["nodes"][0]
    assert ground["geometry"] == {"kind": "plane", "parameters": {"size": [5.0, 6.0], "orientation": "XY"}, "bounds": [5.0, 6.0, 0.0]}
    assert converted.simir["boundaries"][0]["target"] == ground["id"]


def test_zero_tip_radius_is_a_valid_cone_and_zero_inner_radius_is_not_suppressed():
    for shape in ({"op": "cone", "radius_bottom": 2, "radius_top": 0, "height": 3},
                  {"op": "ring", "inner_radius": 0, "outer_radius": 2, "height": 3}):
        prepared = prepare_geometry_ir_for_computation(design({"name": "part", "material": "copper", **shape}))
        assert not prepared.errors
        assert not prepared.suppressed_names


def test_inverted_radii_remain_editable_and_unchanged_but_cannot_form_native_ring():
    ops = design({"op": "ring", "name": "chosen_roles", "inner_radius": 3, "outer_radius": 2,
                  "height": 1, "material": "copper"})
    original = deepcopy(ops)
    assert validate_geometry_ir(ops) == []
    prepared = prepare_geometry_ir_for_computation(ops)
    assert ops == original == prepared.ops
    assert any("Values were not swapped" in error for error in prepared.errors)
    assert not geometry_ir_to_simir(ops).success


@pytest.mark.parametrize("invalid", [None, "", [], {}, 123])
def test_active_shape_missing_material_is_actionable_and_preserved(invalid):
    ops = design(box(material=invalid))
    prepared = prepare_geometry_ir_for_computation(ops)
    assert any("material is missing" in error for error in prepared.errors)
    assert ops[0]["material"] == invalid
    assert not geometry_ir_to_simir(ops).success


@pytest.mark.parametrize("invalid", [None, "not numeric", "2.55", True, float("nan"), float("inf"), -float("inf"), [], {}])
def test_active_nonnumeric_material_cannot_be_replaced_by_library_defaults(invalid):
    prepared = prepare_geometry_ir_for_computation(design(box(eps_r=invalid)))
    assert any("material value eps_r must be a finite number" in error for error in prepared.errors)


def test_unresolved_material_values_cannot_silently_become_air():
    part = box()
    del part["eps_r"]
    converted = geometry_ir_to_simir(design(part))
    assert not converted.success
    assert any("no resolved electrical values" in error for error in converted.errors)


def test_conductivity_alias_preserves_draft_and_explicitly_carries_value_in_si_units():
    ops = design(box(conductivity=12345))
    original = deepcopy(ops)
    converted = geometry_ir_to_simir(ops)
    assert converted.success, converted.errors
    assert ops == original
    value = converted.simir["materials"][0]["domains"]["em"]["conductivity"]
    assert value["value"] == 12345
    assert value["unit"] == "S/m"
    assert any("conductivity is explicitly interpreted in S/m" in warning for warning in converted.warnings)


@pytest.mark.parametrize("properties", [{"conductivity": "unknown"}, {"conductivity": 123, "sigma": 456}])
def test_invalid_or_conflicting_conductivity_is_not_silently_ignored(properties):
    converted = geometry_ir_to_simir(design(box(**properties)))
    assert not converted.success
    assert any("conductivity" in error for error in converted.errors)


@pytest.mark.parametrize("points", [[[0, 0], [2, 2], [0, 2], [2, 0]], [[0, 0], [1, 1], [2, 2]]])
def test_zero_signed_polygon_area_is_not_silently_misclassified_as_suppressed(points):
    ops = design({"op": "polygon_extrude", "name": "polygon", "points": points,
                  "height": 2, "material": "copper"})
    prepared = prepare_geometry_ir_for_computation(ops)
    assert not prepared.suppressed_names
    assert any("zero signed area or intersecting edges" in error for error in prepared.errors)
    assert ops == prepared.ops


def test_missing_ground_material_is_a_visible_legacy_contract_warning():
    prepared = prepare_geometry_ir_for_computation(design({"op": "ground_plane", "size": [2, 3], "thickness": 0}))
    assert not prepared.errors
    assert any("material is not specified" in warning and "copper" in warning for warning in prepared.warnings)


@pytest.mark.parametrize("value", [-1, "width", None, True, float("nan"), float("inf"), 10 ** 1000])
def test_invalid_dimensions_return_diagnostics_without_exception(value):
    result = geometry_ir_to_simir(design(box(size=[value, 2, 3])))
    assert not result.success
    assert any("finite nonnegative" in error for error in result.errors)


@pytest.mark.parametrize("field,value", [("unit", "m"), ("units", {"length": "cm"}), ("length_unit", "inch")])
def test_unsupported_units_require_explicit_conversion(field, value):
    result = geometry_ir_to_simir(design(box(**{field: value})))
    assert not result.success
    assert any("explicitly convert dimensions to millimetres" in error for error in result.errors)


@pytest.mark.parametrize("operation", ["subtract", "union", "intersect", "assign_material"])
@pytest.mark.parametrize("target", ["missing", "disabled"])
def test_operations_cannot_reference_missing_or_suppressed_objects(operation, target):
    change = {"op": operation, "target": target, "tool": "active", "material": "copper"}
    result = geometry_ir_to_simir(design(box("disabled", size=[0, 2, 3]), box(), change))
    assert not result.success
    assert any("references" in error and "object" in error for error in result.errors)
    assert result.simir == {}


@pytest.mark.parametrize("operation", [{"op": []}, {"op": {}}, {"op": "unsupported_shape"},
                                      {"op": "domain", "physics": []},
                                      {"op": "box", "name": [], "size": [1, 2, 3]},
                                      {"op": "port", "type": {"invalid": True}}])
def test_malformed_operation_types_produce_diagnostics_without_exception(operation):
    assert not geometry_ir_to_simir(design(box(), operation)).success


def test_known_but_unrepresented_mutation_fails_instead_of_being_silently_dropped():
    result = geometry_ir_to_simir(design(box(), {"op": "assign_material", "target": "active", "material": "copper"}))
    assert not result.success
    assert any("set material and properties directly on the target shape" in error for error in result.errors)


def test_repair_after_error_reuses_the_preserved_draft():
    ops = design(box(eps_r="unfinished"), box("disabled", size=[0, 2, 3]))
    assert not geometry_ir_to_simir(ops).success
    ops[0]["eps_r"] = 3.0
    result = geometry_ir_to_simir(ops)
    assert result.success, result.errors
    assert len(ops) == 4
    assert result.simir["materials"][0]["domains"]["em"]["relative_permittivity"]["value"] == 3.0
