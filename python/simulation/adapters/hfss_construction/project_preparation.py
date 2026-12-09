"""Prepare ordinary SimIR in an existing owned HFSS session, without analysis.

This is the public lifecycle around ``workflow.build_one``. It neither starts
nor releases a Desktop, and it has no campaign, frequency or material profile.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

from . import workflow
from .batch_worker import close_project, native_readback, no_reparse, plain_evidence
from .model_preparation import NativeCallTrace, _bind_hfss, _require_project_path
from .quantities import native_inventory_equal


SCHEMA = "metaclaw.hfss.project-preparation/1"


class ProjectPreparationFailure(RuntimeError):
    """A rejected native transaction, retaining its build/cleanup evidence."""
    def __init__(self, message, receipt):
        super().__init__(message)
        self.receipt = receipt


def _require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _owned_session(desktop, lease):
    # Reuse the established exact-runtime/lease/ancestry proof. This helper is
    # profile-independent; it does not inspect or compile campaign definitions.
    from .model_preparation_modal_exports import _owned_desktop
    from .model_preparation import AEDT_EXE
    _require(Path(lease.get("executable", "")).resolve() == AEDT_EXE.resolve(),
             "Owned session must name the exact v242 executable")
    _require(lease.get("port") == desktop.port, "Owned session port differs")
    return _owned_desktop(desktop, lease)


def _wrapper_class():
    from ansys.aedt.core.internal.grpc_plugin_dll_class import AedtObjWrapper
    return AedtObjWrapper


@contextmanager
def _prepare_only_trace(wrapper, trace):
    # Reuse NativeCallTrace's policy while retaining an enclosing worker trace.
    # Nested preparation is valid; neither layer can permit an analysis call.
    original = wrapper.__Invoke__
    def invoke(native, name, arguments):
        return trace.invoke(original, native, name, arguments)
    invoke._metaclaw_prepare_only = True
    wrapper.__Invoke__ = invoke
    try:
        yield
    finally:
        wrapper.__Invoke__ = original


def _native_bool(value):
    if type(value) is bool:
        return value
    if type(value) is int and value in (0, 1):
        return bool(value)
    if type(value) is str and value.casefold() in ("true", "false"):
        return value.casefold() == "true"
    raise RuntimeError("Native Model property is not an explicit boolean")


@contextmanager
def prepare_only_native_calls(run_root):
    """Fence an existing owned construction worker through its final release.

    The source stager opts into this wrapper; no SimIR field can execute code
    or choose another native dispatcher. The terminal trace is retained even
    when the worker fails.
    """
    from .batch_worker import atomic_yaml
    root = no_reparse(Path(run_root))
    _require(root.is_absolute() and root.is_dir(), "Existing absolute preparation run root required")
    with (root / "prepare-native-calls.jsonl").open("x", encoding="utf-8") as stream:
        trace = NativeCallTrace(stream)
        try:
            with _prepare_only_trace(_wrapper_class(), trace):
                yield trace
        finally:
            atomic_yaml(root / "prepare-only-trace.yaml", {"schema": "metaclaw.hfss.prepare-only-trace/1",
                **trace.summary(), "accepted": not trace.blocked, "solve_requested": False})
    _require(not trace.blocked, "An analysis operation was attempted during preparation")


def _observe(project, build):
    """Use current native handles, not the construction wrapper's object cache."""
    inventory = plain_evidence(native_readback(project))
    designs = list(project.GetDesigns())
    _require(len(designs) == 1 and str(designs[0].GetDesignType()) == "HFSS",
             "Preparation requires exactly one native HFSS design")
    design = designs[0]
    _require(str(design.GetName()).split(";")[-1] == "Model", "Native design is not Model")
    editor = design.SetActiveEditor("3D Modeler")
    actual = inventory["designs"][0]
    _require(bool(actual["objects"]) and bool(actual["setups"]),
             "Prepared project must contain geometry and a study setup")
    for name, record in actual["objects"].items():
        record["object_id"] = int(editor.GetObjectIDByName(name))
        record["model"] = _native_bool(editor.GetPropertyValue("Geometry3DAttributeTab", name, "Model"))
        _require(record["object_id"] > 0, "Native object identity is unavailable")
    material_names = sorted({record["native_name"] for record in build.get("material_definitions", {}).values()})
    manager = project.GetDefinitionManager().GetManager("Material")
    material_data = {name: plain_evidence(list(manager.GetData(name))) for name in material_names}
    _require(all(material_data.values()), "Native material definition is unavailable")
    return {"inventory": inventory, "material_definitions": material_data}


def _verify_reopened(project, build):
    from .mesh_operations import verify_reopened_mesh
    from .material_assignment import verify_reopened_assignments
    from .planar_bridge import verify_reopened as verify_planar
    from .stl_recovery import verify_reopened as verify_stl
    from .material_identity import verify_reopened_identities
    from .material_constitutive import verify_reopened_constitutive
    from . import quantities
    from . import parameter_units
    return {"mesh": verify_reopened_mesh(project, build.get("native_mesh_readback", {"operations": []})),
            'material_identities': verify_reopened_identities(project, build.get('material_definitions', {})),
            'material_constitutive': verify_reopened_constitutive(project, build.get('material_definitions', {}),
                build.get('design_parameters'), quantities, parameter_units),
            "literal_material_assignments": verify_reopened_assignments(project, build.get("literal_material_assignments", [])),
            "planar_sheets": verify_planar(project, build.get("geometry_readback", [])),
            "stl_facets": verify_stl(project, build.get("geometry_readback", []))}


def prepare_project(simir, project_path, *, input_dir, desktop, hfss_factory,
                    owned_session, progress=None, backend=None):
    """Create/save/close/freshly reopen one generic SimIR project; never solve.

    ``desktop`` must already be a proven caller-owned v242 gRPC session. Its
    launcher remains responsible for licensing, snapshot bootstrap, Job bounds
    and final Desktop release. Paths are explicit, new and never overwritten.
    Only the project created by this call is closed. Source SimIR is copied.
    A receipt proves construction and the stated native persistence checks;
    it does not authorize solving or establish convergence or scientific truth.
    """
    from ..hfss_adapter import HfssPyaedtAdapter
    source = deepcopy(simir)
    assessment = HfssPyaedtAdapter().assess(source)
    _require(assessment.compatible, "SimIR is incompatible with the HFSS adapter: " + str(assessment.to_dict()))
    output, inputs = Path(project_path), Path(input_dir)
    _require(output.is_absolute() and output.suffix.lower() == ".aedt" and not output.exists(),
             "Preparation requires a new absolute .aedt output path")
    _require(inputs.is_absolute() and inputs.is_dir(), "Preparation requires an existing absolute input directory")
    no_reparse(output); no_reparse(inputs)
    output = output.resolve()
    owner = _owned_session(desktop, owned_session)
    baseline = list(desktop.odesktop.GetProjectList())
    _require(output.stem not in baseline, "Requested project name is already loaded")
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt = {"schema": SCHEMA, "accepted": False, "status": "preparing", "project_path": str(output),
               "source_simir_id": source.get("metadata", {}).get("id"), "session": owner,
               "adapter_assessment": assessment.to_dict(), "created": False, "saved": False,
               "reopened": False, "native_persistence_verified": False, "project_closed": False,
               "solve_requested": False, "solve_authorized": False, "solved": False,
               "converged": False, "scientifically_qualified": False,
               "source_assumptions": deepcopy(source.get("metadata", {}).get("assumption_ledger", {})),
               "readiness_scope": "Native construction and persistence; physical inputs and solve readiness remain separate"}
    trace_path = output.with_name(output.stem + ".native-calls.jsonl")
    _require(not trace_path.exists(), "Native preparation trace already exists")
    stream = trace_path.open("x", encoding="utf-8")
    trace = NativeCallTrace(stream)
    receipt["native_call_trace_path"] = str(trace_path)
    app, failure = None, None
    def stage(value):
        receipt["stage"] = value
        if progress:
            progress(value)
    with stream, _prepare_only_trace(_wrapper_class(), trace):
        try:
            stage("create_project")
            app = _bind_hfss(hfss_factory, desktop, str(output))
            _require_project_path(app, output)
            _require(app.oproject.GetName() == output.stem, "Created project name differs")
            receipt["created"] = True
            receipt["build"] = workflow.build_one(app, source, inputs, output, progress=stage, backend=backend)
            _require(receipt["build"].get("accepted") is True and output.is_file() and output.stat().st_size > 0,
                     "Construction did not produce an accepted native project")
            _require_project_path(app, output)
            receipt["saved"] = True
            stage("read_saved_native_definitions")
            receipt["before_close"] = _observe(app.oproject, receipt["build"])
            stage("close_saved_project")
            close_project(desktop, output.stem)
            stage("fresh_native_reopen")
            reopened = desktop.odesktop.OpenProject(str(output))
            _require(reopened is not None and reopened.GetName() == output.stem, "Native fresh reopen failed")
            initial_app = app
            app = _bind_hfss(hfss_factory, desktop, reopened.GetName())
            _require(app is not initial_app, "Fresh reopen requires a new HFSS wrapper")
            _require_project_path(app, output)
            receipt["reopened"] = True
            stage("verify_fresh_native_definitions")
            receipt["after_reopen"] = _observe(app.oproject, receipt["build"])
            literal_names = {row['backend_name'] for row in receipt['build'].get('design_parameters', {}).get('declarations', [])}
            conductivity_names = {row['backend_name'] for row in receipt['build'].get('design_parameters', {}).get('declarations', [])
                                  if row.get('dimension') == 'conductivity'}
            symbolic_materials = {row['native_name']: {setter['hfss_property']+':=' for setter in row.get('setters', [])
                                  if setter.get('parameterized') is True}
                                  for row in receipt['build'].get('material_definitions', {}).values()}
            _require(native_inventory_equal(receipt["before_close"], receipt["after_reopen"],
                         literal_variable_names=literal_names, conductivity_variable_names=conductivity_names,
                         symbolic_material_properties=symbolic_materials),
                     "Native geometry/material/source/setup inventory changed across fresh reopen")
            receipt["reopened_verification"] = _verify_reopened(app.oproject, receipt["build"])
            if 'setups' in receipt['build']:
                stage('verify_reopened_saved_setup_sweep_properties')
                from .setups import verify_saved_setups
                receipt['reopened_saved_setup_verification'] = verify_saved_setups(output, receipt['build']['setups'])
            receipt["native_persistence_verified"] = True
        except Exception as error:
            failure = error
            if isinstance(error, workflow.BuildFailure):
                receipt["build"] = error.report
            receipt["error"] = {"type": type(error).__name__, "message": str(error), "stage": receipt.get("stage")}
        finally:
            try:
                loaded = list(desktop.odesktop.GetProjectList())
                if output.stem in loaded and output.stem not in baseline:
                    # Path proof prevents closing an accidentally selected project.
                    _require(app is not None, "Cannot identify the partially created project for cleanup")
                    _require_project_path(app, output)
                    close_project(desktop, output.stem)
                receipt["project_closed"] = output.stem not in list(desktop.odesktop.GetProjectList())
                _require(set(desktop.odesktop.GetProjectList()) == set(baseline),
                         "Caller project inventory changed during preparation")
                _require(_owned_session(desktop, owned_session) == owner, "Owned session identity changed")
            except Exception as error:
                receipt["cleanup_error"] = {"type": type(error).__name__, "message": str(error)}
                failure = failure or error
    receipt["native_call_trace"] = trace.summary()
    receipt["analyze_calls"] = trace.summary()["analyze_calls"]
    if trace.blocked:
        failure = failure or RuntimeError("An analysis operation was attempted during preparation")
    if failure is not None:
        receipt["status"] = "failed"
        raise ProjectPreparationFailure(str(failure), receipt) from failure
    receipt.update(accepted=True, status="prepared_saved_reopened", stage="complete")
    return receipt
