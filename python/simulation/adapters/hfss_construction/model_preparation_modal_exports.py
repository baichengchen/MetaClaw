"""Source-bound modal export from a fresh project in a caller-owned Desktop.

No Desktop is launched or borrowed. The source must be absent from the supplied
owned session. Only this operation's freshly opened project is closed. Native
definition writes, analysis and saves are fenced throughout open/bind/read/query.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import sys

from . import model_preparation_em as em
from .model_preparation_contract import AUTHORIZATIONS,PERIODIC_KIND,validate_preparation_contract
from .model_preparation import _bind_hfss,_require_project_path
from .model_preparation_exports import _owned,bind_prepared_geometry,_prepared_geometry_location
from .model_preparation_geometry import readback_materials,verify_material_readback,verify_geometry_readback


SCHEMA="metaclaw.hfss.fresh-reopen-modal-export/1"


def require(condition,message):
    if not condition:raise ValueError("HFSS source-bound modal export: "+message)


class ModalExportMutationRejected(RuntimeError):pass
class NativeModalSolutionUnavailable(RuntimeError):pass


class ReadOnlyNativeFence:
    """Wrap the real gRPC boundary, retaining any existing outer trace/fence."""
    def __init__(self,source_project_name=None):
        self.calls=Counter();self.blocked=[];self.lifecycle_method=None;self.navigation_allowed=False
        self.navigation_targets={"SetActiveProject":source_project_name,"SetActiveDesign":"Model","SetActiveEditor":"3D Modeler"}

    @contextmanager
    def wrapper_binding(self):
        require(not self.navigation_allowed,"nested wrapper navigation scope")
        self.navigation_allowed=True
        try:yield
        finally:self.navigation_allowed=False

    @contextmanager
    def lifecycle(self,name):
        require(name in ("OpenProject","CloseProject") and self.lifecycle_method is None,"invalid/nested native lifecycle scope")
        self.lifecycle_method=name
        try:yield
        finally:self.lifecycle_method=None

    @contextmanager
    def installed(self,wrapper):
        original=wrapper.__Invoke__
        require(not getattr(original,"_metaclaw_modal_readonly",False),"native modal read-only fence is already installed")
        def invoke(native,name,arguments):
            navigation=(self.navigation_allowed and name in self.navigation_targets and self.navigation_targets[name] is not None and
                        isinstance(arguments,(tuple,list)) and len(arguments)==1 and arguments[0]==self.navigation_targets[name])
            allowed=(name==self.lifecycle_method or navigation or
                     name.startswith(("Get","Has","Does","Is")))
            if not allowed:
                self.blocked.append(name)
                raise ModalExportMutationRejected("Native definition mutation/analysis forbidden during modal export: "+name)
            self.calls[name]+=1
            return original(native,name,arguments)
        invoke._metaclaw_modal_readonly=True
        wrapper.__Invoke__=invoke
        try:yield self
        finally:wrapper.__Invoke__=original

    def summary(self):
        return {"boundary":"PyAEDT1.0.1.AedtObjWrapper.__Invoke__","native_method_counts":dict(self.calls),
                "blocked_native_mutations":list(self.blocked),"analyze_calls":0}


def _wrapper_class():
    from ansys.aedt.core.internal.grpc_plugin_dll_class import AedtObjWrapper
    return AedtObjWrapper


def _owned_desktop(desktop,lease):
    require(sys.version_info[:3]==(3,11,7) and os.name=="nt" and importlib.metadata.version("pyaedt")=="1.0.1" and
            importlib.metadata.version("pythonnet")=="3.1.0","exact admitted Python/PyAEDT/pythonnet Windows runtime required")
    from .batch_worker import owned_process
    import psutil
    process=owned_process(psutil,lease)
    require(desktop.aedt_process_id==process.pid and desktop.is_grpc_api is True and str(desktop.aedt_version_id)=="2024.2" and
            os.getpid() in [parent.pid for parent in process.parents()],"caller-owned v242 Desktop identity/ancestry required")
    return {"pid":process.pid,"creation_time":process.create_time(),"executable":process.exe(),"version":"2024.2","transport":"gRPC"}


def _state(path):
    value=path.stat()
    return value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,value.st_ctime_ns


def _initialize_native_handles(app):
    """Materialize pinned PyAEDT's lazy handles before navigation is fenced.

    AedtObjects.oeditor selects the 3D editor on first access. Postprocessing
    and the material catalog also initialize module handles lazily. Initialize
    those within the exact source/Model/editor navigation scope, then require
    observation and numerical queries to use cached handles and getters only.
    """
    require(app.modeler.oeditor is not None,"native 3D modeler editor unavailable")
    names=("oproject","odesign","oeditor","oboundary","oanalysis","osolution","oreportsetup",
           "ooutput_variable","ofieldsreporter","omaterial_manager","materials","post")
    for name in names:
        require(getattr(app,name) is not None,"native lazy handle unavailable: "+name)
    require(app.materials.omaterial_manager is not None and app.post.oeditor is not None and app.post.ofieldsreporter is not None,
            "native material/postprocessing lazy handles unavailable")
    return {"initialized_handles":list(names),"editor":"3D Modeler","design":"Model",
            "navigation_allowed_after_initialization":False}


def _inputs(canonical,receipt,source,output,solution):
    from .batch_worker import no_reparse
    validate_preparation_contract(canonical)
    require(canonical["model_kind"]==PERIODIC_KIND,"periodic canonical contract required")
    em.require_v242_em_support(canonical)
    require(receipt.get("accepted") is True and receipt.get("case_id")==canonical["model_id"] and
            receipt.get("schema")=="metaclaw.hfss_model_preparation_receipt/1" and
            receipt.get("analyze_calls")==0 and receipt.get("solved") is False and receipt.get("qualified") is False and
            receipt.get("authorizations")==AUTHORIZATIONS,"accepted model-only preparation provenance required")
    expected,historical,_=_prepared_geometry_location(receipt,source)
    require(source.is_absolute() and source.suffix.lower()==".aedt" and source.resolve()==expected and source.is_file() and source.stat().st_size>0,
            "exact prepared source native project required")
    no_reparse(source);no_reparse(output)
    require(output.is_absolute() and output.suffix.lower()==".json" and not output.exists() and output.resolve()!=source.resolve(),
            "new absolute modal export JSON path required")
    require(solution==em.SETUP_NAME+" : "+em.SWEEP_NAME,"exact prepared pilot:sweep solution required")
    verify_geometry_readback(canonical,receipt["construction_geometry"]["asset_mapping"],historical)
    require(isinstance(receipt.get("construction_em"),dict),"native EM construction provenance required")


def _observe(app,canonical,receipt,source):
    from .model_preparation_saved_attributes import saved_attribute_context
    context=saved_attribute_context(app,source)
    require(context["design_name"]=="Model","exact prepared Model design required")
    geometry=bind_prepared_geometry(app,canonical,receipt,project_path=source)
    materials=readback_materials(app,canonical)
    require(verify_material_readback(canonical,materials) is True,"current canonical material values differ")
    definitions=em.readback_em_for_existing_solution_export(app,canonical,receipt["construction_em"],project_path=source)
    return {"design_name":context["design_name"],"geometry":geometry,"materials":materials,"definitions":definitions}


def _solution_state(app,solution):
    """v242 Solutions16-40--42: exclude imports and query actual matrix data."""
    raw=app.osolution.GetValidISolutionList(False)
    names=[] if raw is None else list(raw)
    require(all(isinstance(value,str) for value in names),"native available-solution names are unsupported")
    selector=solution.split(":")
    matches=[name for name in names if len(name.split(":"))==2 and
             [part.strip() for part in name.split(":")]==[part.strip() for part in selector]]
    exists=app.osolution.HasMatrixData(":".join(part.strip() for part in selector),"")
    require(type(exists) in (bool,int) and exists in (0,1),"native HasMatrixData result is unsupported")
    require(len(matches)<=1,"native solved-sweep selector is ambiguous")
    return {"native_existing_solutions":names,"matching_native_selector":matches[0] if matches else None,
            "matrix_data_exists":bool(exists),"matrix_data_selector":":".join(part.strip() for part in selector),
            "design_variation":"","imported_solutions_included":False}


def export_prepared_multimode_columns(canonical,preparation_receipt,source_project_path,output_path,*,
                                      desktop,hfss_factory,owned_session,solution=em.SETUP_NAME+" : "+em.SWEEP_NAME):
    """Fresh-open/read/query/read/close an existing solution, with no solve/save.

    Pending global X/Y calibration does not block raw native-column diagnostics.
    The source-bound payload proves native definitions, not convergence, result
    accuracy or the native-to-global polarization/phase transformation. Failure
    exceptions retain ``modal_export_observation`` including owned-project close.
    """
    source=Path(source_project_path);output=Path(output_path)
    _inputs(canonical,preparation_receipt,source,output,solution)
    identity=_owned_desktop(desktop,owned_session)
    original_state=_state(source);fence=ReadOnlyNativeFence(source.stem)
    observation={"schema":SCHEMA,"accepted":False,"native_identity":identity,"source_project_path":str(source.resolve()),
                 "case_id":canonical["model_id"],"native_project_opened":False,"native_project_closed":False,
                 "saved_definition_file_unchanged":False,"analyze_calls":0,"solve_performed":False,
                 "converged":False,"scientifically_validated":False,"qualified":False,"authorizations":dict(AUTHORIZATIONS)}
    opened=None;failure=None;cleanup=[];before=None;payload=None
    raw=output.with_name(output.stem+"-unbound-native-diagnostic.json")
    require(not raw.exists(),"new raw diagnostic evidence path required")
    with fence.installed(_wrapper_class()):
        baseline=list(desktop.odesktop.GetProjectList())
        require(len(baseline)==len(set(baseline)) and source.stem not in baseline,
                "source project must not already be loaded; no saved/discarded existing project is permitted")
        try:
            with fence.lifecycle("OpenProject"):desktop.odesktop.OpenProject(str(source.resolve()))
            current=list(desktop.odesktop.GetProjectList())
            added=[name for name in current if name not in baseline]
            require(added==[source.stem] and set(current)==set(baseline)|{source.stem},"fresh source open changed another native project")
            opened=source.stem;observation["native_project_opened"]=True
            with fence.wrapper_binding():
                app=_bind_hfss(hfss_factory,desktop,str(source.resolve()),design="Model")
                observation["native_handle_initialization"]=_initialize_native_handles(app)
            _require_project_path(app,source)
            require(_owned(app,owned_session)["pid"]==identity["pid"],"fresh wrapper escaped the owned native session")
            before=_observe(app,canonical,preparation_receipt,source);observation["before"]=before
            numerical=_solution_state(app,solution);observation["native_solution_observation"]=numerical
            if numerical["matching_native_selector"] is None or numerical["matrix_data_exists"] is not True:
                raise NativeModalSolutionUnavailable("Prepared project has no existing native data for "+solution)
            try:em.export_unbound_multimode_diagnostic(app,canonical,raw,solution=solution)
            except em.NativeModalDataUnavailable as error:
                raise NativeModalSolutionUnavailable("Native modal report returned no existing solved data") from error
            payload=json.loads(raw.read_text(encoding="utf-8"))
            em.validate_unbound_multimode_diagnostic(canonical,payload)
            after=_observe(app,canonical,preparation_receipt,source);observation["after"]=after
            require(after==before,"native geometry/material/mode/reference definitions changed during modal queries")
            observation["native_solution_observation_after"]=_solution_state(app,solution)
            require(observation["native_solution_observation_after"]==numerical,"native matrix-data selector changed during modal queries")
            require(_owned_desktop(desktop,owned_session)==identity and _state(source)==original_state,
                    "owned session or saved source definitions changed during modal export")
            require(not fence.blocked,"native definition mutation was attempted during modal export")
        except BaseException as error:failure=error
        finally:
            if before is not None and "after" not in observation:
                try:
                    observation["after"]=_observe(app,canonical,preparation_receipt,source)
                    require(observation["after"]==before,"native definitions changed during failed/no-data modal observation")
                except BaseException as error:cleanup.append(error)
            if "native_solution_observation" in observation and "native_solution_observation_after" not in observation:
                try:
                    observation["native_solution_observation_after"]=_solution_state(app,solution)
                    require(observation["native_solution_observation_after"]==observation["native_solution_observation"],
                            "native matrix-data selector changed during failed/no-data observation")
                except BaseException as error:cleanup.append(error)
            if opened is None:
                try:
                    if source.stem in list(desktop.odesktop.GetProjectList()):
                        opened=source.stem;observation["native_project_opened"]=True
                except BaseException as error:cleanup.append(error)
            if opened is not None:
                try:
                    with fence.lifecycle("CloseProject"):desktop.odesktop.CloseProject(opened)
                    require(list(desktop.odesktop.GetProjectList())==baseline,"opened source failed to close or another native project changed")
                    observation["native_project_closed"]=True
                except BaseException as error:cleanup.append(error)
            try:
                require(_state(source)==original_state,"source native project changed during read-only export")
                observation["saved_definition_file_unchanged"]=True
            except BaseException as error:cleanup.append(error)
            if fence.blocked and not isinstance(failure,ModalExportMutationRejected):
                cleanup.append(ModalExportMutationRejected("A native mutation/navigation was attempted during modal export: "+", ".join(fence.blocked)))
    observation["native_call_trace"]=fence.summary()
    errors=([failure] if failure is not None else [])+cleanup
    if errors:
        error=errors[0] if len(errors)==1 else BaseExceptionGroup("Modal export and owned-project cleanup failed",errors)
        error.modal_export_observation=observation
        raise error
    observation["accepted"]=True
    plan=em.output_plan(canonical)
    bound={"schema":"metaclaw.hfss.multimode-columns/1","solution":solution,
           "native_input_columns":payload["queried_incident_trace_indices"],"native_outgoing_modes":payload["queried_outgoing_trace_indices"],
           "frequencies_ghz":payload["frequencies_ghz"],"coefficients_re_im":payload["coefficients_re_im"],
           "entire_all_mode_incident_matrix":False,"phase_convention":"exp(+j*omega*t)","normalization":"native_power_wave_modal_impedance",
           "evanescent_convention":"native_generalized_modal_field_amplitude_not_real_power","native_rhs_reduction_proven":False,
           "requested_global_input_columns":plan["requested_global_input_columns"],"native_to_global_basis_transform":None,
           "native_to_global_basis_qualified":False,"campaign_binding_verified":True,"native_definition_observation":observation,
           "raw_unbound_diagnostic_path":str(raw.resolve())}
    try:
        validation=em.validate_multimode_columns(canonical,bound)
        with output.open("x",encoding="utf-8") as stream:json.dump(bound,stream,indent=2,allow_nan=False);stream.write("\n")
        reopened=json.loads(output.read_text(encoding="utf-8"))
        require(reopened==bound and em.validate_multimode_columns(canonical,reopened)==validation,
                "independent source-bound modal file readback differs")
    except BaseException as error:
        observation["accepted"]=False;error.modal_export_observation=observation
        raise
    return {**observation,"path":str(output.resolve()),"validation":validation,"campaign_binding_verified":True,
            "native_to_global_basis_qualified":False}
