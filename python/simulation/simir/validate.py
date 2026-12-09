from __future__ import annotations

from metaclaw_core import yaml_io
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping


REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = REPO_ROOT / "src" / "agents" / "ir" / "simir.schema.yaml"
FREQUENCY_FACTORS_HZ = {
    "hz": 1.0,
    "khz": 1.0e3,
    "mhz": 1.0e6,
    "ghz": 1.0e9,
    "thz": 1.0e12,
}
PARAMETER_UNITS = {
    "dimensionless": "1",
    "length": "mm",
    "frequency": "GHz",
    "angle": "deg",
    "time": "ns",
    "conductivity": "S/m",
    "density": "kg/m^3",
    "electric_field": "V/m",
    "impedance": "ohm",
    "power": "W",
}
PERFECT_BOUNDARY_KINDS = {"pec", "pmc"}
PERFECT_BOUNDARY_SIDES = {
    "x_min",
    "x_max",
    "y_min",
    "y_max",
    "z_min",
    "z_max",
}
PERFECT_BOUNDARY_APPLICATIONS = {"boundary", "symmetry_plane"}
PERFECT_BOUNDARY_SOLID_GEOMETRY_KINDS = {"box", "sphere", "cylinder"}


@lru_cache(maxsize=1)
def load_simir_schema() -> Dict[str, Any]:
    return yaml_io.read_yaml(SCHEMA_PATH)


def validate_simir(document: Mapping[str, Any]) -> List[str]:
    """Validate a SimIR document against schema and semantic references.

    The JSON Schema catches structural mistakes. The semantic pass catches
    cross-reference mistakes such as a node pointing at a missing frame or
    material. If the optional jsonschema package is not available, the semantic
    pass still runs and reports that schema validation was skipped.
    """
    errors: List[str] = []
    schema = load_simir_schema()

    try:
        from jsonschema import Draft202012Validator

        validator = Draft202012Validator(schema)
        for err in sorted(validator.iter_errors(document), key=lambda item: list(item.path)):
            path = _format_path(err.path)
            errors.append(f"{path}: {err.message}" if path else err.message)
    except ImportError:
        errors.append("jsonschema is not installed; JSON Schema validation could not run.")
    except Exception as exc:
        errors.append(f"SimIR schema validation failed: {type(exc).__name__}: {exc}")

    errors.extend(_validate_semantics(document))
    return errors


def _validate_semantics(document: Mapping[str, Any]) -> List[str]:
    errors: List[str] = []
    if not isinstance(document, Mapping):
        return ["SimIR document must be an object"]

    parameters_by_id = _validate_parameters(document, errors)
    _validate_parameter_references(document, parameters_by_id, errors)
    frame_ids = _ids(document.get("frames", []), "frames", errors)
    material_ids = _ids(document.get("materials", []), "materials", errors)
    node_ids = _ids(document.get("nodes", []), "nodes", errors)
    excitation_ids = _ids(document.get("excitations", []), "excitations", errors)
    sensor_ids = _ids(document.get("sensors", []), "sensors", errors)
    materials_by_id = {
        item.get("id"): item
        for item in _as_list(document.get("materials"))
        if isinstance(item, Mapping) and isinstance(item.get("id"), str)
    }
    nodes_by_id = {
        item.get("id"): item
        for item in _as_list(document.get("nodes"))
        if isinstance(item, Mapping) and isinstance(item.get("id"), str)
    }

    if "world" not in frame_ids:
        errors.append("frames: missing required world frame")

    for index, frame in enumerate(_as_list(document.get("frames"))):
        if not isinstance(frame, Mapping):
            continue
        parent = frame.get("parent")
        if parent is not None and parent not in frame_ids:
            errors.append(f"frames[{index}].parent references missing frame {parent!r}")

    for index, node in enumerate(_as_list(document.get("nodes"))):
        if not isinstance(node, Mapping):
            continue
        frame = node.get("frame")
        if frame not in frame_ids:
            errors.append(f"nodes[{index}].frame references missing frame {frame!r}")
        errors.extend(_validate_imported_asset_geometry(index, node))
        for slot_index, slot in enumerate(_as_list(node.get("material_slots"))):
            if not isinstance(slot, Mapping):
                continue
            material_id = slot.get("material_id")
            if material_id not in material_ids:
                errors.append(
                    f"nodes[{index}].material_slots[{slot_index}].material_id references missing material {material_id!r}"
                )

    for index, relation in enumerate(_as_list(document.get("relations"))):
        if not isinstance(relation, Mapping):
            continue
        for key in ("source", "target"):
            value = relation.get(key)
            if value not in node_ids:
                errors.append(f"relations[{index}].{key} references missing node {value!r}")

    for index, excitation in enumerate(_as_list(document.get("excitations"))):
        if not isinstance(excitation, Mapping):
            continue
        frame = excitation.get("frame")
        if frame not in frame_ids:
            errors.append(f"excitations[{index}].frame references missing frame {frame!r}")
        target = excitation.get("target_node")
        if target and target not in node_ids:
            errors.append(f"excitations[{index}].target_node references missing node {target!r}")

    for index, sensor in enumerate(_as_list(document.get("sensors"))):
        if not isinstance(sensor, Mapping):
            continue
        node_id = sensor.get("node_id")
        if node_id not in node_ids:
            errors.append(f"sensors[{index}].node_id references missing node {node_id!r}")

    for index, boundary in enumerate(_as_list(document.get("boundaries"))):
        if not isinstance(boundary, Mapping):
            continue
        target = boundary.get("target")
        if target and target not in node_ids and target not in frame_ids and target != "domain":
            errors.append(f"boundaries[{index}].target references unknown target {target!r}")
        errors.extend(_validate_perfect_boundary(index, boundary, nodes_by_id))

    study_ids = _ids(document.get("studies", []), "studies", errors)
    if not study_ids:
        errors.append("studies: at least one study is required")
    for index, study in enumerate(_as_list(document.get("studies"))):
        if not isinstance(study, Mapping):
            continue
        for node_id in _as_list(study.get("target_nodes")):
            if node_id not in node_ids:
                errors.append(f"studies[{index}].target_nodes references missing node {node_id!r}")
        errors.extend(_validate_study_frequency_sweeps(index, study, parameters_by_id))
        errors.extend(
            _validate_material_frequency_coverage(
                index, study, nodes_by_id, materials_by_id, parameters_by_id
            )
        )
        if not _as_list(study.get("outputs")):
            errors.append(f"studies[{index}].outputs must include at least one result spec")

    # Keep these variables intentionally read: duplicate checks above populate errors.
    _ = excitation_ids, sensor_ids
    return errors


def _validate_perfect_boundary(
    boundary_index: int,
    boundary: Mapping[str, Any],
    nodes_by_id: Mapping[str, Mapping[str, Any]],
) -> List[str]:
    """Validate the closed PEC/PMC selector contract independently of JSON Schema."""

    kind = str(boundary.get("kind") or "").casefold()
    if kind not in PERFECT_BOUNDARY_KINDS:
        return []

    path = f"boundaries[{boundary_index}]"
    errors: List[str] = []
    target = boundary.get("target")
    if not isinstance(target, str) or target not in nodes_by_id:
        return [f"{path}.target must reference an existing scene node for {kind.upper()}"]

    node = nodes_by_id[target]
    geometry = node.get("geometry") if isinstance(node.get("geometry"), Mapping) else {}
    geometry_kind = str(geometry.get("kind") or "")
    properties = boundary.get("properties")
    if not isinstance(properties, Mapping):
        return [f"{path}.properties must select one exact {kind.upper()} assignment"]

    keys = set(properties)
    if "side" in properties:
        if not keys <= {"side", "application"}:
            errors.append(
                f"{path}.properties side selection accepts only 'side' and optional 'application'"
            )
        side = properties.get("side")
        if side not in PERFECT_BOUNDARY_SIDES:
            errors.append(
                f"{path}.properties.side must be one of {sorted(PERFECT_BOUNDARY_SIDES)!r}"
            )
        application = properties.get("application", "boundary")
        if application not in PERFECT_BOUNDARY_APPLICATIONS:
            errors.append(
                f"{path}.properties.application must be 'boundary' or 'symmetry_plane'"
            )
        if geometry_kind != "box":
            errors.append(
                f"{path}.target must reference box geometry for an exact side selection"
            )
        return errors

    if properties.get("assignment") == "object":
        if not keys <= {"assignment", "source_semantics"}:
            errors.append(
                f"{path}.properties object selection accepts only 'assignment' and optional 'source_semantics'"
            )
        source_semantics = properties.get("source_semantics")
        if source_semantics is not None and (
            not isinstance(source_semantics, str) or not source_semantics.strip()
        ):
            errors.append(f"{path}.properties.source_semantics must be non-empty when provided")
        if geometry_kind not in {"plane", "imported_asset"}:
            errors.append(
                f"{path}.target object assignment must reference plane or imported_asset geometry"
            )
        if isinstance(node.get("material_slots"), list) and node.get("material_slots"):
            errors.append(
                f"{path}.target object assignment requires an unmaterialized sheet roster"
            )
        return errors

    if properties.get("selection") == "exterior_faces_except_ports":
        if keys != {"selection", "exclude_nodes"}:
            errors.append(
                f"{path}.properties exterior selection requires exactly 'selection' and 'exclude_nodes'"
            )
        exclude_nodes = properties.get("exclude_nodes")
        if (
            not isinstance(exclude_nodes, list)
            or not exclude_nodes
            or any(not isinstance(item, str) or not item for item in exclude_nodes)
            or len(set(exclude_nodes)) != len(exclude_nodes)
        ):
            errors.append(
                f"{path}.properties.exclude_nodes must be a non-empty unique list of node IDs"
            )
        else:
            for node_id in exclude_nodes:
                excluded = nodes_by_id.get(node_id)
                excluded_geometry = (
                    excluded.get("geometry")
                    if isinstance(excluded, Mapping)
                    and isinstance(excluded.get("geometry"), Mapping)
                    else {}
                )
                if excluded_geometry.get("kind") != "plane":
                    errors.append(
                        f"{path}.properties.exclude_nodes references non-plane node {node_id!r}"
                    )
        if geometry_kind not in PERFECT_BOUNDARY_SOLID_GEOMETRY_KINDS:
            errors.append(
                f"{path}.target must reference solid primitive geometry for exterior-face selection"
            )
        return errors

    errors.append(
        f"{path}.properties must use exact side, object, or exterior_faces_except_ports selection"
    )
    return errors


def _validate_parameters(
    document: Mapping[str, Any], errors: List[str]
) -> Dict[str, Mapping[str, Any]]:
    """Validate the solver-neutral independent parameter table.

    Parameter lookup is deliberately case-insensitive because AEDT design
    variables are case-insensitive.  The declaration spelling remains the
    authority used by adapters and evidence reports.
    """

    result: Dict[str, Mapping[str, Any]] = {}
    for index, parameter in enumerate(_as_list(document.get("parameters"))):
        path = f"parameters[{index}]"
        if not isinstance(parameter, Mapping):
            continue  # JSON Schema reports the structural error.
        parameter_id = parameter.get("id")
        if not isinstance(parameter_id, str) or not parameter_id:
            continue
        key = parameter_id.casefold()
        if key in result:
            errors.append(
                f"{path}.id duplicates parameter {result[key].get('id')!r} case-insensitively"
            )
            continue
        result[key] = parameter
        dimension = parameter.get("dimension")
        expected_unit = PARAMETER_UNITS.get(str(dimension))
        if expected_unit is not None and parameter.get("unit") != expected_unit:
            errors.append(
                f"{path}.unit must be {expected_unit!r} for dimension {dimension!r}"
            )
        value = parameter.get("value")
        if not _finite_number(value):
            errors.append(f"{path}.value must be finite")
            continue
        minimum = parameter.get("minimum")
        maximum = parameter.get("maximum")
        if minimum is not None and not _finite_number(minimum):
            errors.append(f"{path}.minimum must be finite when provided")
        if maximum is not None and not _finite_number(maximum):
            errors.append(f"{path}.maximum must be finite when provided")
        if _finite_number(minimum) and _finite_number(maximum) and float(minimum) > float(maximum):
            errors.append(f"{path}.minimum must not exceed maximum")
        if _finite_number(minimum) and float(value) < float(minimum):
            errors.append(f"{path}.value is below minimum")
        if _finite_number(maximum) and float(value) > float(maximum):
            errors.append(f"{path}.value is above maximum")
    return result


def _validate_parameter_references(
    value: Any,
    parameters_by_id: Mapping[str, Mapping[str, Any]],
    errors: List[str],
    *,
    path: str = "",
    seen: set[int] | None = None,
) -> None:
    """Reject dangling or expression-shaped references anywhere in SimIR."""

    if seen is None:
        seen = set()
    if isinstance(value, Mapping):
        identity = id(value)
        if identity in seen:
            errors.append(f"{path or '$'} contains a reference cycle")
            return
        seen.add(identity)
        if "parameter_id" in value:
            parameter_id = value.get("parameter_id")
            if set(value) != {"parameter_id"}:
                errors.append(
                    f"{path or '$'} parameter reference may contain only parameter_id"
                )
            if not isinstance(parameter_id, str) or parameter_id.casefold() not in parameters_by_id:
                errors.append(
                    f"{path or '$'}.parameter_id references missing parameter {parameter_id!r}"
                )
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            _validate_parameter_references(
                item, parameters_by_id, errors, path=child, seen=seen
            )
        seen.remove(identity)
    elif isinstance(value, list):
        identity = id(value)
        if identity in seen:
            errors.append(f"{path or '$'} contains a reference cycle")
            return
        seen.add(identity)
        for index, item in enumerate(value):
            _validate_parameter_references(
                item,
                parameters_by_id,
                errors,
                path=f"{path}[{index}]",
                seen=seen,
            )
        seen.remove(identity)


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _resolve_parameter_scalar(
    value: Any,
    parameters_by_id: Mapping[str, Mapping[str, Any]],
    *,
    dimension: str | None = None,
) -> float | None:
    if _finite_number(value):
        return float(value)
    if not isinstance(value, Mapping) or set(value) != {"parameter_id"}:
        return None
    parameter_id = value.get("parameter_id")
    if not isinstance(parameter_id, str):
        return None
    parameter = parameters_by_id.get(parameter_id.casefold())
    if parameter is None or (dimension is not None and parameter.get("dimension") != dimension):
        return None
    raw = parameter.get("value")
    return float(raw) if _finite_number(raw) else None


def _validate_imported_asset_geometry(node_index: int, node: Mapping[str, Any]) -> List[str]:
    geometry = node.get("geometry")
    if not isinstance(geometry, Mapping) or geometry.get("kind") != "imported_asset":
        return []
    asset = geometry.get("asset")
    if not isinstance(asset, Mapping):
        return []  # Structural schema validation reports this more precisely.
    path = asset.get("path")
    if not isinstance(path, str):
        return []
    prefix = f"nodes[{node_index}].geometry.asset.path"
    errors: List[str] = []
    if "\\" in path:
        errors.append(f"{prefix} must use normalized forward slashes")
    if "\x00" in path or any(ord(char) < 32 for char in path):
        errors.append(f"{prefix} contains a control character")
    if path.startswith("/") or re.match(r"^[A-Za-z]:", path) or "://" in path:
        errors.append(f"{prefix} must be a repository-relative local path")
    segments = path.split("/")
    if any(segment in {"", ".", ".."} for segment in segments):
        errors.append(f"{prefix} must be normalized and cannot contain empty, '.' or '..' segments")
    return errors


def _validate_material_frequency_coverage(
    study_index: int,
    study: Mapping[str, Any],
    nodes_by_id: Mapping[str, Mapping[str, Any]],
    materials_by_id: Mapping[str, Mapping[str, Any]],
    parameters_by_id: Mapping[str, Mapping[str, Any]],
) -> List[str]:
    requested_ranges = _study_requested_frequency_ranges_hz(study, parameters_by_id)
    if not requested_ranges:
        return []

    errors: List[str] = []
    for node in _study_nodes(study, nodes_by_id):
        node_id = node.get("id", "")
        for slot_index, slot in enumerate(_as_list(node.get("material_slots"))):
            if not isinstance(slot, Mapping):
                continue
            material_id = slot.get("material_id")
            material = materials_by_id.get(material_id)
            if not isinstance(material, Mapping):
                continue
            em_domain = material.get("domains", {}).get("em") if isinstance(material.get("domains"), Mapping) else None
            if not isinstance(em_domain, Mapping):
                continue
            for property_name, property_payload in em_domain.items():
                if not isinstance(property_payload, Mapping):
                    continue
                valid_ranges = _property_frequency_valid_ranges_hz(
                    property_payload, parameters_by_id
                )
                if not valid_ranges:
                    continue
                for requested in requested_ranges:
                    if not any(_range_covers(valid_range, requested) for valid_range in valid_ranges):
                        errors.append(
                            "studies[{study_index}] frequency request {label} ({start:g}-{stop:g} Hz) exceeds "
                            "material {material_id!r} EM property {property_name!r} valid frequency range on "
                            "node {node_id!r} material_slots[{slot_index}]".format(
                                study_index=study_index,
                                label=requested["label"],
                                start=requested["start_hz"],
                                stop=requested["stop_hz"],
                                material_id=material_id,
                                property_name=property_name,
                                node_id=node_id,
                                slot_index=slot_index,
                            )
                        )
    return errors


def _study_nodes(study: Mapping[str, Any], nodes_by_id: Mapping[str, Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    target_nodes = [item for item in _as_list(study.get("target_nodes")) if isinstance(item, str)]
    if target_nodes:
        return [nodes_by_id[item] for item in target_nodes if item in nodes_by_id]
    return list(nodes_by_id.values())


def _study_requested_frequency_ranges_hz(
    study: Mapping[str, Any],
    parameters_by_id: Mapping[str, Mapping[str, Any]],
) -> List[Dict[str, float | str]]:
    ranges: List[Dict[str, float | str]] = []
    frequency_hz = _frequency_quantity_hz(study.get("frequency"), parameters_by_id)
    if frequency_hz is not None:
        ranges.append({"label": "frequency", "start_hz": frequency_hz, "stop_hz": frequency_hz})

    legacy_sweep = _range_frequency_bounds_hz(
        study.get("frequency_sweep"), parameters_by_id
    )
    if legacy_sweep is not None:
        ranges.append({"label": "frequency_sweep", "start_hz": legacy_sweep[0], "stop_hz": legacy_sweep[1]})

    for source_key, sweep_index, sweep in _frequency_sweep_entries(study):
        if not isinstance(sweep, Mapping):
            continue
        bounds = _range_frequency_bounds_hz(sweep, parameters_by_id)
        if bounds is None:
            continue
        name = sweep.get("name", sweep.get("id", sweep_index))
        ranges.append(
            {
                "label": f"{source_key}[{sweep_index}] {name}",
                "start_hz": bounds[0],
                "stop_hz": bounds[1],
            }
        )
    return ranges


def _property_frequency_valid_ranges_hz(
    property_payload: Mapping[str, Any],
    parameters_by_id: Mapping[str, Mapping[str, Any]],
) -> List[tuple[float, float]]:
    ranges: List[tuple[float, float]] = []
    valid_range = property_payload.get("valid_range")
    if isinstance(valid_range, Mapping):
        bounds = _range_frequency_bounds_hz(
            valid_range.get("frequency"), parameters_by_id
        )
        if bounds is not None:
            ranges.append(bounds)

    for range_payload in _as_list(property_payload.get("valid_ranges")):
        bounds = _library_frequency_range_bounds_hz(range_payload)
        if bounds is not None:
            ranges.append(bounds)
    return ranges


def _range_frequency_bounds_hz(
    range_payload: Any,
    parameters_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[float, float] | None:
    if not isinstance(range_payload, Mapping):
        return None
    parameters = parameters_by_id or {}
    start = _frequency_quantity_hz(
        range_payload.get("start"), parameters, allow_zero=True
    )
    stop = _frequency_quantity_hz(
        range_payload.get("stop"), parameters, allow_zero=True
    )
    if start is None or stop is None:
        return None
    return (min(start, stop), max(start, stop))


def _library_frequency_range_bounds_hz(range_payload: Any) -> tuple[float, float] | None:
    if not isinstance(range_payload, Mapping):
        return None
    unit = range_payload.get("unit")
    if not isinstance(unit, str) or unit.casefold() not in FREQUENCY_FACTORS_HZ:
        return None
    minimum = range_payload.get("min")
    maximum = range_payload.get("max")
    if isinstance(minimum, bool) or isinstance(maximum, bool):
        return None
    if not isinstance(minimum, (int, float)) and not isinstance(maximum, (int, float)):
        return None
    low = float(minimum if isinstance(minimum, (int, float)) else maximum)
    high = float(maximum if isinstance(maximum, (int, float)) else minimum)
    if low < 0 or high < 0:
        return None
    factor = FREQUENCY_FACTORS_HZ[unit.casefold()]
    return (min(low, high) * factor, max(low, high) * factor)


def _frequency_quantity_hz(
    quantity: Any,
    parameters_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    allow_zero: bool = False,
) -> float | None:
    if not isinstance(quantity, Mapping):
        return None
    value = quantity.get("value")
    unit = quantity.get("unit")
    resolved = _resolve_parameter_scalar(
        value, parameters_by_id or {}, dimension="frequency"
    )
    if resolved is None:
        return None
    if resolved < 0 or (resolved == 0 and not allow_zero):
        return None
    if not isinstance(unit, str):
        return None
    factor = FREQUENCY_FACTORS_HZ.get(unit.casefold())
    if factor is None:
        return None
    return resolved * factor


def _range_covers(valid_range: tuple[float, float], requested_range: Mapping[str, float | str]) -> bool:
    return valid_range[0] <= float(requested_range["start_hz"]) and float(requested_range["stop_hz"]) <= valid_range[1]


def _validate_study_frequency_sweeps(
    study_index: int,
    study: Mapping[str, Any],
    parameters_by_id: Mapping[str, Mapping[str, Any]],
) -> List[str]:
    errors: List[str] = []
    sweep_names: set[str] = set()
    for source_key, sweep_index, sweep in _frequency_sweep_entries(study):
        path = f"studies[{study_index}].{source_key}[{sweep_index}]"
        if not isinstance(sweep, Mapping):
            continue
        name = sweep.get("name", sweep.get("id"))
        if isinstance(name, str) and name:
            if name in sweep_names:
                errors.append(f"{path}.name duplicates frequency sweep {name!r} in the same study")
            sweep_names.add(name)

        if "frequencies" in sweep:
            values = sweep["frequencies"]
            closed_interpolation = (
                study.get('id') == 'coax_full_network' and sweep.get('name') == 'AllHarmonics'
                and sweep.get('sweep_type') == 'Interpolating' and sweep.get('save_fields') is False
                and study.get('solver_hints', {}).get('coax_dual_sweep_policy') == {
                    'kind': 'graded_surface_dual_sweep_v1',
                    'interpolation_tolerance_percent': .1, 'maximum_basis_solutions': 16})
            if (not isinstance(values, list) or not 1 <= len(values) <= 1024 or
                    (sweep.get("sweep_type") != "Discrete" and not closed_interpolation)
                    or any(k in sweep for k in ("start", "stop", "points"))):
                errors.append(f"{path}: exact frequencies require a Discrete roster or the closed coax interpolation contract without range fields")
                continue
            resolved = [_quantity_value_unit(v, parameters_by_id, dimension="frequency") for v in values]
            if any(v is None or v[1] not in ("Hz", "kHz", "MHz", "GHz") for v in resolved):
                errors.append(f"{path}.frequencies must be positive explicit frequency quantities")
            else:
                factors = {"Hz": 1, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}
                hz = [v[0]*factors[v[1]] for v in resolved]
                if any(a >= b for a, b in zip(hz, hz[1:])):
                    errors.append(f"{path}.frequencies must strictly increase")
            continue

        start = _quantity_value_unit(
            sweep.get("start"), parameters_by_id, dimension="frequency"
        )
        stop = _quantity_value_unit(
            sweep.get("stop"), parameters_by_id, dimension="frequency"
        )
        if start is None:
            errors.append(f"{path}.start must be a positive quantity")
        if stop is None:
            errors.append(f"{path}.stop must be a positive quantity")
        if start is not None and stop is not None:
            start_value, start_unit = start
            stop_value, stop_unit = stop
            if start_unit != stop_unit:
                errors.append(f"{path}.start and stop must use the same unit")
            elif stop_value <= start_value:
                errors.append(f"{path}.stop must be greater than start")

    for output_index, output in enumerate(_as_list(study.get("outputs"))):
        if not isinstance(output, Mapping):
            continue
        setup_sweep = _output_setup_sweep(output)
        if setup_sweep is None or setup_sweep == "LastAdaptive":
            continue
        if setup_sweep not in sweep_names:
            errors.append(
                f"studies[{study_index}].outputs[{output_index}].properties.setup_sweep references missing "
                f"frequency sweep {setup_sweep!r}"
            )
    return errors


def _frequency_sweep_entries(study: Mapping[str, Any]) -> List[tuple[str, int, Any]]:
    entries: List[tuple[str, int, Any]] = []
    for key in ("frequency_sweeps", "sweeps"):
        for index, sweep in enumerate(_as_list(study.get(key))):
            entries.append((key, index, sweep))
    return entries


def _quantity_value_unit(
    value: Any,
    parameters_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    dimension: str | None = None,
) -> tuple[float, str] | None:
    if not isinstance(value, Mapping):
        return None
    number = value.get("value")
    unit = value.get("unit")
    resolved = _resolve_parameter_scalar(
        number, parameters_by_id or {}, dimension=dimension
    )
    if resolved is None:
        return None
    if resolved <= 0:
        return None
    if not isinstance(unit, str) or not unit:
        return None
    return resolved, unit


def _output_setup_sweep(output: Mapping[str, Any]) -> str | None:
    properties = output.get("properties")
    if not isinstance(properties, Mapping):
        return None
    for key in ("setup_sweep", "sweep", "solution_sweep"):
        value = properties.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _ids(values: Any, label: str, errors: List[str]) -> set[str]:
    seen: set[str] = set()
    for index, item in enumerate(_as_list(values)):
        if not isinstance(item, Mapping):
            errors.append(f"{label}[{index}] must be an object")
            continue
        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id:
            errors.append(f"{label}[{index}].id must be a non-empty string")
            continue
        if item_id in seen:
            errors.append(f"{label}: duplicate id {item_id!r}")
        seen.add(item_id)
    return seen


def _format_path(path: Iterable[Any]) -> str:
    pieces = []
    for part in path:
        if isinstance(part, int):
            pieces.append(f"[{part}]")
        else:
            if pieces:
                pieces.append(".")
            pieces.append(str(part))
    return "".join(pieces)
