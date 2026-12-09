"""One original source-cache copy with geometry-only native C/J readbacks.

This support diagnostic is excluded from the physical-condition index. It adds
no launcher, trace, converter, RF definitions, analysis or qualification.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import time
import traceback

from .model_preparation_contract import AUTHORIZATIONS,validate_preparation_contract
from .model_preparation import _require,_utc,_plain,_bind_hfss,_require_project_path,_verify_geometry_only_registry


SCHEMA="metaclaw.hfss.native-source-cache-diagnostic/1"


def prepare_source_cache_diagnostic(hfss,canonical,project_path,*,descriptor,runtime,desktop,hfss_factory,
                                    backend,asset_paths,native_importer,progress=None,delivery_path=None,
                                    component_probe_strategy="clipboard_clone"):
    """Prepare ONE unchanged source asset and retain complete fresh readbacks."""
    from .batch_worker import no_reparse
    from .model_preparation_geometry import prepare_geometry,readback_geometry,_native_inventory,source_stl_summary
    from .units import set_native_length_unit
    validate_preparation_contract(canonical)
    _require(component_probe_strategy in ("clipboard_clone","native_duplicate_translate"),"Unknown component probe strategy")
    probe_options=({"component_probe_strategy":component_probe_strategy}
                   if component_probe_strategy!="clipboard_clone" else {})
    legacy={"kind","asset_id"}
    interpreted=legacy|{"point_coincidence_tolerance","source_coordinate_frame","verify_native_facets"}
    extent_fields=legacy|{"native_model_extent","source_coordinate_frame","verify_native_facets"}
    _require(isinstance(descriptor,dict) and set(descriptor) in (legacy,interpreted,extent_fields)
             and descriptor["kind"]=="native_source_cache_probe","Unknown or expanded native source-cache diagnostic")
    raw_tolerance=set(descriptor)==interpreted;native_extent=set(descriptor)==extent_fields
    exact_facets=raw_tolerance or native_extent
    if raw_tolerance:
        _require(type(descriptor["point_coincidence_tolerance"]) is float and descriptor["point_coincidence_tolerance"]==1e-9
                 and descriptor["source_coordinate_frame"]=="identity" and descriptor["verify_native_facets"] is True,
                 "Only the explicit raw1e-9 source-identity import diagnostic is admitted")
    if native_extent:
        _require(type(descriptor["native_model_extent"]) is int and descriptor["native_model_extent"]==100
            and descriptor["source_coordinate_frame"]=="identity" and descriptor["verify_native_facets"] is True
            and component_probe_strategy=="clipboard_clone","Only original-STL extent100 identity clipboard probing is admitted")
    _require(callable(native_importer),"Source-cache diagnostic requires the explicit owned cache callback")
    root=Path(runtime)
    _require(root.is_absolute() and root.is_dir(),"Diagnostic requires an absolute staged runtime")
    no_reparse(root)
    def new_path(value):
        path=Path(value)
        _require(path.is_absolute() and ".." not in path.parts and path.suffix.lower()==".aedt" and not path.exists(),
                 "Diagnostic native targets must be new absolute .aedt paths")
        no_reparse(path)
        return path
    target=new_path(project_path)
    destination=new_path(delivery_path) if delivery_path is not None else None
    checkpoint=target.with_name("cache-geometry-checkpoint.aedt")
    _require(checkpoint.resolve()!=target.resolve() and (destination is None or
             destination.resolve() not in {target.resolve(),checkpoint.resolve()}),"Diagnostic native paths must be distinct")
    matches=[row for row in canonical["geometry_assets"] if row["asset_id"]==descriptor["asset_id"]]
    _require(len(matches)==1 and matches[0].get("format")=="stl" and matches[0].get("length_unit")=="mm",
             "Diagnostic requires exactly one unchanged original STL asset in millimetres")
    asset=deepcopy(matches[0]);role=asset["material_role"]
    parent_asset=deepcopy(asset)
    _require(not exact_facets or (role=="conductive_pla" and asset["model"] is True),
             "Exact raw import diagnostic requires the modeled original conductive-PLA source")
    _require(asset["path"] in asset_paths,"Original diagnostic asset is absent from staged source mapping")
    source=Path(asset_paths[asset["path"]])
    no_reparse(source)
    _require(source.is_absolute() and source.is_file() and source.suffix.lower()==".stl" and
             source.resolve().is_relative_to(root.resolve()),"Cache diagnostic source must be the original staged STL")
    _require(source.resolve() not in {path.resolve() for path in (target,checkpoint,destination) if path is not None},
             "Diagnostic output cannot overwrite its original asset")
    from .mesh_preflight import check_stl_budget
    check_stl_budget(source)
    source_geometry=source_stl_summary(source) if exact_facets else None
    if native_extent:
        _require(all(abs(value)<500 for corner in source_geometry["bounds_mm"] for value in corner),
                 "Extent100 source exceeds native ±500 model-unit limits")
    if exact_facets:
        asset["transform_matrix4x4"]=[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]
        asset["expected_bounds_mm"]=deepcopy(source_geometry["bounds_mm"])
    if asset["model"] is False:new_path(checkpoint)
    _require(hfss.desktop_class.aedt_process_id==desktop.aedt_process_id and hfss.desktop_class.port==desktop.port
             and hfss.odesign.GetName()=="Model","Diagnostic wrapper is outside the owned prepared Model design")
    _require(not _native_inventory(hfss) and not list(hfss.modeler.object_names),"Diagnostic requires an empty native design")
    view=deepcopy(canonical)
    view["geometry_assets"]=[deepcopy(asset)];view["control_geometry"]=[]
    view["materials"]={key:deepcopy(canonical["materials"][key]) for key in {role,"air"}}
    report={"schema":SCHEMA,"created_at":_utc(),"case_id":"DIAG_CACHE_"+canonical["model_id"]+"_"+asset["asset_id"],
        "source_case_id":canonical["model_id"],"asset_id":asset["asset_id"],"source_asset":parent_asset,
        "source_authority_path":asset["path"],"staged_source_path":str(source),"source_format":"stl","derivative_used":False,
        "diagnostic_only":True,"excluded_from_campaign_project_index":True,"parent_condition_prepared":False,
        "preparation_scope":"support_source_cache_geometry_diagnostic","accepted":False,"native_created":False,
        "native_saved":False,"native_reopened":False,"project_path":str(target),"full_contract_verified":False,
        "qualified":False,"authorizations":dict(AUTHORIZATIONS),"solved":False,"converged":False,
        "scientifically_validated":False,"analyze_calls":0,"native_cache_admitted_for_campaign":False,
        "cache_qualification_scope":"one_original_asset_copy_and_fresh_target_readbacks_only","broad_native_speedup_claimed":False,
        "material_role":role,"canonical_model_flag":asset["model"],"canonical_solve_inside":asset["solve_inside"],
        "component_probe_strategy":component_probe_strategy,
        "rf_material_properties_pending":bool(role=="tpu" and asset["model"] is False)}
    if exact_facets:
        report.update(diagnostic_asset=deepcopy(asset),source_geometry=deepcopy(source_geometry),
            diagnostic_coordinate_frame="original_source_identity",parent_assembly_transform_tested=False,
            full_native_facet_comparison_pending=True,exact_native_facet_equivalence_verified=False)
    if raw_tolerance:report.update(raw_point_coincidence_tolerance=1e-9,point_coincidence_tolerance_units_documented=False)
    if native_extent:report.update(native_model_extent_requested=100,raw_point_tolerance_override=False,
        construction_scale_power=0,native_scale_allowed=False,direct_native_coordinate_captures={},native_extent_readbacks={})
    if asset["model"] is False:report["geometry_checkpoint_path"]=str(checkpoint)
    began=time.monotonic();calls=[];wrappers=[hfss]
    def stage(name):
        report["stage"]=name
        if progress:progress(name)
    def importer(target_app,node,path,options):
        _require(target_app is hfss and node.get("id")==asset["asset_id"] and Path(path).resolve()==source.resolve(),
                 "Cache callback target/node/original source identity differs")
        _require(options.get("healing") is False and options.get("reduce_stl") is False and
                 options.get("merge_planar_faces") is False and options.get("input_file_unit")=="mm",
                 "Source-cache diagnostic refuses healing, reduction, merging or implicit source units")
        start=time.monotonic();observation=native_importer(target_app,node,path,options)
        _require(isinstance(observation,dict) and observation.get("verified") is True and
                 observation.get("operation")=="native_source_coordinate_support_copy" and observation.get("analyze_calls")==0
                 and Path(observation.get("requested_source_path","")).resolve()==source.resolve()
                 and isinstance(observation.get("assignment"),list) and observation["assignment"]
                 and observation.get("actual_native_format","stl")=="stl",
                 "Owned cache callback did not prove one original STL source-coordinate copy")
        if raw_tolerance:
            _require(observation.get("native_import_interpretation")=={
                "point_coincidence_tolerance":1e-9,"units_documented":False}
                and observation.get("actual_import_call",{}).get("point_coincidence_tolerance")==1e-9,
                "Cache callback did not retain the actual raw import-interpretation parameter")
        if native_extent:
            _require(observation.get("native_import_interpretation")=={"native_model_extent":100,"units":"mm",
                    "internal_scaling_documentation":"extent100_disables_default_divide100"}
                and observation.get("actual_source_extent_observation",{}).get("model_extent")==100
                and observation.get("target_extent_observation",{}).get("model_extent")==100,
                "Cache callback did not prove native extent100 on both source support and target")
        calls.append(deepcopy(observation));report["cache_copy_observation"]=deepcopy(observation)
        report["cache_callback_seconds"]=time.monotonic()-start
        return observation
    def read(app,path=None):
        if path is not None:_require_project_path(app,path)
        geometry=readback_geometry(app,view,report["construction_geometry"]["asset_mapping"],backend=backend,project_path=path,**probe_options)
        _require(not geometry["unmapped_native_objects"],"Diagnostic contains unexpected native objects outside the complete selected asset")
        registry=_verify_geometry_only_registry(app)
        if native_extent:
            from .units import observe_native_model_extent
            report["native_extent_readbacks"][str(path) if path else "constructed_current_project"]=observe_native_model_extent(app,expected=100,project_path=path)
        return geometry,registry
    def direct(app,label):
        if not native_extent:return
        from .model_preparation_import_diagnostic import _capture_native_coordinates
        names=[name for item in report["construction_geometry"]["asset_mapping"]["assets"] for name in item["object_names"]]
        stage("complete_direct_native_coordinates_"+label)
        try:
            observed=_capture_native_coordinates(app,names,target.parent/"native-coordinate-captures"/(label+".jsonl"),
                phase=label,frame="original_source_identity")
            report["direct_native_coordinate_captures"][label]=observed
            _require(observed["closed_two_face_shell"] and observed["face_count"]==source_geometry["triangle_count"]
                and observed["edge_count"]==source_geometry["source_edge_count"],"Native direct target topology differs from complete original STL")
        except BaseException as error:
            report["direct_native_coordinate_captures"][label]=getattr(error,"hfss_direct_coordinate_capture",
                report["direct_native_coordinate_captures"].get(label,{"complete":False,"error":str(error)}))
            raise
    def export_facets(app,label):
        names=[name for item in report["construction_geometry"]["asset_mapping"]["assets"] for name in item["object_names"]]
        observed=sum(len(app.modeler.oeditor.GetFaceIDs(name)) for name in names)
        measurement={"expected_original_triangle_count":source_geometry["triangle_count"],"native_face_count":observed,
                     "all_imported_objects":names,"source_asset_transform":deepcopy(asset["transform_matrix4x4"]),
                     "full_facet_comparison_pending":True}
        report.setdefault("native_geometry_exports",{})[label]=measurement
        _require(observed==source_geometry["triangle_count"],"Native raw import changed the complete original facet count")
        directory=target.parent/"native-geometry-exports";directory.mkdir(exist_ok=True)
        path=directory/(label+".step")
        _require(not path.exists(),"Refusing to overwrite native facet export evidence")
        _require(app.modeler.export_3d_model(file_name=label,file_path=str(directory),file_format=".step",
                     assignment_to_export=names) is True,"Native source facet export failed")
        _require(path.is_file() and path.stat().st_size>0,"Native source facet export is empty")
        measurement.update(path=str(path),size_bytes=path.stat().st_size)
    def close(app):
        name=app.oproject.GetName();desktop.odesktop.CloseProject(name)
        _require(name not in list(desktop.odesktop.GetProjectList()),"Diagnostic native project did not close")
    def fresh(path):
        project=desktop.odesktop.OpenProject(str(path));_require(project is not None,"Diagnostic native project did not reopen")
        app=_bind_hfss(hfss_factory,desktop,project.GetName(),"Model")
        _require(all(app is not previous for previous in wrappers) and app.odesign.GetName()=="Model"
                 and app.oproject.GetName()==project.GetName(),"Diagnostic fresh wrapper identity differs")
        wrappers.append(app);_require_project_path(app,path)
        return app
    try:
        stage("empty_geometry_only_registry")
        report["initial_registry"]=_verify_geometry_only_registry(hfss)
        stage("units")
        report["native_units"]=set_native_length_unit(hfss.modeler,"mm")
        stage("one_original_source_cache_copy")
        report["construction_geometry"]=prepare_geometry(hfss,view,backend=backend,asset_paths=asset_paths,native_importer=importer,
            geometry_checkpoint_path=checkpoint if asset["model"] is False else None,**probe_options)
        _require(len(calls)==1,"Diagnostic must exercise exactly one actual cache callback")
        mapping=report["construction_geometry"]["asset_mapping"]["assets"]
        _require(len(mapping)==1 and mapping[0]["asset_id"]==asset["asset_id"] and mapping[0]["material_role"]==role
                 and mapping[0]["transform_matrix4x4"]==asset["transform_matrix4x4"] and mapping[0]["applied_transform_count"]==1
                 and sorted(mapping[0]["object_names"])==sorted(calls[0]["assignment"]),
                 "Diagnostic dropped source objects, changed material role or changed the exact one-time transform")
        report["native_created"]=True
        stage("independent_constructed_geometry_readback")
        report["constructed_geometry"],report["constructed_registry"]=read(hfss,checkpoint if asset["model"] is False else None)
        direct(hfss,"before-save")
        if exact_facets:export_facets(hfss,"before-save")
        stage("save")
        target.parent.mkdir(parents=True,exist_ok=True);new_path(target)
        _require(hfss.save_project(str(target)) is True and target.is_file() and target.stat().st_size>0,
                 "Diagnostic native SaveAs failed")
        _require_project_path(hfss,target);report.update(native_saved=True,project_bytes=target.stat().st_size)
        close(hfss);report["native_closed_before_reopen"]=True
        stage("independent_reopened_geometry_readback")
        observed=fresh(target);report["native_reopened"]=True
        report["reopened_native_project_path"]=_require_project_path(observed,target)
        report["reopened_geometry"],report["reopened_registry"]=read(observed,target)
        direct(observed,"after-reopen")
        if exact_facets:export_facets(observed,"after-reopen")
        if destination is not None:
            stage("retained_native_save")
            destination.parent.mkdir(parents=True,exist_ok=True);new_path(destination)
            report.update(retained_project_path=str(destination),retained_native_saved=False,retained_native_reopen_verified=False)
            _require(observed.save_project(str(destination)) is True and destination.is_file() and destination.stat().st_size>0,
                     "Retained diagnostic native SaveAs failed")
            _require_project_path(observed,destination);report["retained_native_saved"]=True
            close(observed);stage("retained_native_reopen_readback")
            final=fresh(destination)
            report["retained_native_project_path"]=_require_project_path(final,destination)
            report["retained_geometry"],report["retained_registry"]=read(final,destination)
            direct(final,"retained-reopen")
            if exact_facets:export_facets(final,"retained-reopen")
            close(final);report.update(retained_native_reopen_verified=True,retained_project_bytes=destination.stat().st_size)
        else:close(observed)
        report.update(accepted=True,status="support_source_cache_saved_reopened_verified",stage="complete",reopened_project_closed=True,
                      elapsed_seconds=time.monotonic()-began)
        return _plain(report)
    except BaseException as error:
        report.update(accepted=False,status="support_source_cache_diagnostic_failed",error=str(error),traceback=traceback.format_exc(),
                      elapsed_seconds=time.monotonic()-began,cleanup_delegated_to_common_owned_worker=True)
        if hasattr(error,"hfss_component_probe_diagnostic"):
            report["hfss_component_probe_diagnostic"]=_plain(error.hfss_component_probe_diagnostic)
        error.preparation_receipt=_plain(report)
        raise
