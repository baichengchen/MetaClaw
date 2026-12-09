"""Translate supported SimIR length labels at the native AEDT unit boundary.

PyAEDT 1.0.1's AedtUnits.length setter accepts ``meter``, whereas SimIR uses
``m``. This is an alias, not a coordinate conversion. STL import uses the same
native token while retaining the source token separately. Geometry expressions,
source asset bytes, tolerances and source documents are unchanged.
"""
from __future__ import annotations


_SOURCE_NATIVE_LENGTH_UNITS = {"m": "meter", "cm": "cm", "mm": "mm", "um": "um", "nm": "nm", "in": "in"}


def native_length_unit(source_unit):
    """Return the pinned native spelling for an already supported source unit."""
    if not isinstance(source_unit, str) or source_unit not in _SOURCE_NATIVE_LENGTH_UNITS:
        raise ValueError(f"Unsupported source length unit {source_unit!r}")
    return _SOURCE_NATIVE_LENGTH_UNITS[source_unit]


def canonical_length_unit(unit):
    """Normalize only the known native/source alias; never convert a scale."""
    if isinstance(unit, str):
        if unit == "meter":
            return "m"
        if unit in _SOURCE_NATIVE_LENGTH_UNITS:
            return unit
    raise ValueError(f"Unsupported length-unit readback {unit!r}")


def length_units_equivalent(first, second):
    """Whether two known labels denote exactly the same numerical length unit."""
    try:
        return canonical_length_unit(first) == canonical_length_unit(second)
    except ValueError:
        return False


def read_native_length_unit(modeler):
    """Read the native editor directly, avoiding the PyAEDT units cache."""
    value = modeler.oeditor.GetModelUnits()
    canonical_length_unit(value)
    return value


def set_native_length_unit(modeler, source_unit):
    """Set an empty construction design's units with rescaling disabled."""
    native_unit = native_length_unit(source_unit)
    modeler.rescale_model = False
    modeler.model_units = native_unit
    actual = read_native_length_unit(modeler)
    if not length_units_equivalent(actual, source_unit):
        raise RuntimeError(f"Native model length unit {actual!r} differs from source {source_unit!r}")
    return {"source_length_unit": source_unit, "requested_native_length_unit": native_unit,
            "native_length_unit": actual, "canonical_length_unit": canonical_length_unit(actual),
            "numeric_coordinate_scale": 1, "rescale_model": False,
            "readback_api": "oeditor.GetModelUnits", "source_units_rewritten": False}


def stl_import_unit_binding(source_unit):
    """Lower a declared STL unit token; actual imported size still needs proof.

    The model-unit alias is also emitted at the native STLFileUnit boundary.
    This is a requested token, not evidence of the importer's interpretation.
    """
    return {"schema": "metaclaw.hfss-stl-import-unit-binding/1",
            "source_length_unit": source_unit,
            "requested_native_length_unit": native_length_unit(source_unit),
            "native_parameter": "STLFileUnit", "numeric_coordinate_scale": 1,
            "source_units_rewritten": False, "source_asset_bytes_modified": False,
            "native_import_interpretation_verified": False,
            "required_verification": "Source-bound native object types/counts/materials and aggregate bounds"}


def observe_native_model_extent(hfss, expected=100, project_path=None):
    """Read current saved GeometryCore, bound to the actual native project/design."""
    if type(expected) is not int or expected not in (100, 10000):
        raise ValueError("Native model extent observation requires exactly100 or10000")
    from .model_preparation_saved_attributes import saved_attribute_context
    from .model_preparation_em import _one
    context = saved_attribute_context(hfss, project_path)
    values = _one(_one(context["design"], "ModelSetup"), "GeometryCore")["values"]
    result = {"units": values.get("Units"), "model_extent": values.get("ModelExtents"),
              "saved_project_path": str(context["project_path"]), "design_name": context["design_name"],
              "observation_source": "current design-bound saved native GeometryCore",
              "native_setter_used_for_observation": False}
    if (read_native_length_unit(hfss.modeler) != "mm" or result["units"] != "mm"
            or type(result["model_extent"]) is not int or result["model_extent"] != expected):
        raise RuntimeError(f"Native model extent{expected} was not verified/preserved in current saved design")
    return result


def apply_native_model_extent(hfss, extent, checkpoint_path):
    """Apply only the verified extent100 literal after unit setters, then freshly save/read."""
    from pathlib import Path
    from .batch_worker import no_reparse
    if type(extent) is not int or extent != 100:
        raise ValueError("Only the explicit native model extent100 diagnostic is supported")
    path = Path(checkpoint_path)
    if not path.is_absolute() or path.suffix.casefold() != ".aedt" or path.exists():
        raise ValueError("Native extent checkpoint must be a fresh absolute .aedt path")
    path = no_reparse(path)
    if read_native_length_unit(hfss.modeler) != "mm":
        raise RuntimeError("Native extent100 requires unchanged millimetres before applying the parameter")
    design = str(hfss.odesign.GetName())
    hfss.modeler.oeditor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False, "Max Model Extent:=", 100])
    path.parent.mkdir(parents=True, exist_ok=True)
    if hfss.save_project(str(path)) is not True or not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError("Fresh native model extent checkpoint failed")
    result = observe_native_model_extent(hfss, expected=100, project_path=path)
    if result["design_name"] != design:
        raise RuntimeError("Native extent checkpoint changed the current design")
    return result


def apply_native_model_extent_current(hfss, extent, *, project_path, owned_run_root):
    """Apply extent100 to an existing mutable owned project and save in place.

    The caller binds this wrapper to its already admitted owned Desktop. This
    helper additionally refuses a source outside that run, any project/design
    navigation, and a SaveAs operation. Saved readback remains independent of
    the submitted native parameter.
    """
    from pathlib import Path
    from .batch_worker import no_reparse
    from .model_preparation_saved_attributes import native_project_path
    if type(extent) is not int or extent != 100:
        raise ValueError("Only the explicit native model extent100 is supported")
    root = Path(owned_run_root)
    path = Path(project_path)
    if not root.is_absolute() or not path.is_absolute() or not root.is_dir():
        raise ValueError("Native extent save requires an existing absolute owned run root and project")
    root = no_reparse(root).resolve(strict=True)
    path = no_reparse(path).resolve(strict=True)
    if not path.is_relative_to(root) or path.parent == root.parent:
        raise ValueError("Native extent save project is outside its owned mutable run root")
    actual = native_project_path(hfss, path)
    design = str(hfss.odesign.GetName())
    if not design or read_native_length_unit(hfss.modeler) != "mm":
        raise RuntimeError("Native extent100 requires the current named millimetre design")
    hfss.modeler.oeditor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False, "Max Model Extent:=", 100])
    if native_project_path(hfss, path) != actual or str(hfss.odesign.GetName()) != design:
        raise RuntimeError("Native extent parameter changed the owned project/design")
    if hfss.save_project() is not True:
        raise RuntimeError("Current owned native model extent save failed")
    if native_project_path(hfss, path) != actual or str(hfss.odesign.GetName()) != design:
        raise RuntimeError("Native extent save changed the owned project/design")
    result = observe_native_model_extent(hfss, expected=100, project_path=path)
    if result["design_name"] != design:
        raise RuntimeError("Native extent save changed the current design")
    return {**result, "owned_run_root": str(root), "save_mode": "current_owned_project",
            "save_as_performed": False}


def render_standalone_helpers():
    """Embed this reviewed source in standalone generated runners at generation time.

    The generated runner needs no repository import. This extracts only our
    own functions, so the native and generated routes share one implementation.
    """
    import inspect
    import textwrap
    functions = (native_length_unit, canonical_length_unit, length_units_equivalent,
                 read_native_length_unit, set_native_length_unit, stl_import_unit_binding)
    return ("_SOURCE_NATIVE_LENGTH_UNITS = " + repr(_SOURCE_NATIVE_LENGTH_UNITS) + "\n\n" +
            "\n\n".join(textwrap.dedent(inspect.getsource(function)).rstrip() for function in functions))
