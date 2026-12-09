"""One lossless CAD-import diagnostic inside the active adapter's owned worker.

This is support geometry, excluded from the physical-condition index. It does
not launch, attach, mesh, analyze or qualify a campaign model.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import time

from .model_preparation_contract import AUTHORIZATIONS


def _capture_native_coordinates(app,names,path,*,phase,frame):
    """Stream the complete native topology and direct coordinates, without sampling."""
    from .model_preparation import _require
    ed=app.modeler.oeditor
    _require(ed.GetModelUnits()=="mm" and ed.GetActiveCoordinateSystem()=="Global",
             "Complete native coordinate capture requires millimetres and Global WCS")
    _require(not path.exists(),"Refusing to overwrite direct native coordinate evidence")
    path.parent.mkdir(parents=True,exist_ok=True)
    summary={"path":str(path),"phase":phase,"frame":frame,"length_unit":"mm","coordinate_system":"Global",
        "complete":False,"sampled":False,"vertex_count":0,"edge_count":0,"face_count":0,
        "body_count":len(names),"vertex_bounds_mm":None,"native_volume_sum_mm3":0.,"closed_two_face_shell":True,
        "oriented_facet_equivalence_verified":False}
    def ids(values):
        result=[]
        for value in values:
            _require(type(value) is int or isinstance(value,str) and value.isdecimal(),"Invalid native topology identity")
            result.append(int(value))
        _require(all(value>0 for value in result) and len(set(result))==len(result),"Duplicate or nonpositive native identity")
        return result
    def point(values):
        raw=list(values)
        _require(len(raw)==3 and all(type(value) is not bool for value in raw),"Invalid native coordinate vector")
        parsed=[float(value) for value in raw]
        _require(all(math.isfinite(value) for value in parsed),"Nonfinite direct native coordinates")
        return {"native_return":[str(value) for value in raw],"xyz_mm":parsed}
    lower=[math.inf]*3;upper=[-math.inf]*3
    seen={"vertex":set(),"edge":set(),"face":set()}
    try:
        with path.open("x",encoding="utf8") as stream:
            def emit(row):stream.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
            emit({"record":"header",**summary,"native_pid":app.desktop_class.aedt_process_id,
                  "native_port":app.desktop_class.port,"design_name":app.odesign.GetName()})
            for name in names:
                vertices=ids(ed.GetVertexIDsFromObject(name));edges=ids(ed.GetEdgeIDsFromObject(name));faces=ids(ed.GetFaceIDs(name))
                for kind,roster in (("vertex",vertices),("edge",edges),("face",faces)):
                    _require(roster and not seen[kind].intersection(roster),"Native object topology is empty or multiply owned")
                    seen[kind].update(roster)
                object_identity=ids([ed.GetObjectIDByName(name)])[0]
                raw_volume=ed.GetObjectVolume(name);volume=float(raw_volume)
                _require(math.isfinite(volume),"Nonfinite direct native volume")
                summary["native_volume_sum_mm3"]+=volume
                emit({"record":"body","name":name,"native_object_id":object_identity,
                      "vertex_count":len(vertices),"edge_count":len(edges),"face_count":len(faces),
                      "native_volume_return":str(raw_volume)})
                vertex_set=set(vertices);edge_set=set(edges)
                edge_incidence={};edge_uses={identity:0 for identity in edges}
                for identity in vertices:
                    observed=point(ed.GetVertexPosition(identity))
                    emit({"record":"vertex","object_name":name,"id":identity,**observed})
                    for axis in range(3):
                        lower[axis]=min(lower[axis],observed["xyz_mm"][axis]);upper[axis]=max(upper[axis],observed["xyz_mm"][axis])
                    summary["vertex_count"]+=1
                for identity in edges:
                    endpoints=ids(ed.GetVertexIDsFromEdge(identity))
                    _require(len(endpoints)==2 and set(endpoints)<=vertex_set,"Native straight-facet edge incidence differs")
                    edge_incidence[identity]=set(endpoints)
                    positions={str(parameter):point(ed.GetEdgePositionAtNormalizedParameter(identity,parameter))
                               for parameter in (0.0,0.5,1.0)}
                    emit({"record":"edge","object_name":name,"id":identity,"vertex_ids":endpoints,
                          "direct_parameter_coordinates":positions,"curve_geometry_equivalence_verified":False})
                    summary["edge_count"]+=1
                for identity in faces:
                    face_vertices=ids(ed.GetVertexIDsFromFace(identity));face_edges=ids(ed.GetEdgeIDsFromFace(identity))
                    _require(set(face_vertices)<=vertex_set and set(face_edges)<=edge_set and
                             len(face_vertices)>=3 and len(face_edges)>=3,"Native face incidence is incomplete")
                    _require(set(face_vertices)==set().union(*(edge_incidence[identity] for identity in face_edges)),
                             "Native face vertices differ from its complete edge incidence")
                    for edge_identity in face_edges:edge_uses[edge_identity]+=1
                    emit({"record":"face","object_name":name,"id":identity,"vertex_ids":face_vertices,
                          "edge_ids":face_edges,"native_roster_order_is_oriented_loop":False})
                    summary["face_count"]+=1
                if not all(count==2 for count in edge_uses.values()):
                    summary["closed_two_face_shell"]=False
            summary.update(complete=True,vertex_bounds_mm=[lower,upper])
            emit({"record":"completion",**summary})
    except BaseException as error:
        summary["error"]=str(error)
        error.hfss_direct_coordinate_capture=deepcopy(summary)
        raise
    return summary


def prepare_import_diagnostic(hfss, canonical, project_path, *, descriptor, runtime,
                              desktop, hfss_factory, backend, asset_paths, progress=None,
                              delivery_path=None,component_probe_strategy="clipboard_clone"):
    from .batch_worker import contained, no_reparse
    from .model_preparation import _require, _bind_hfss, _require_project_path, _verify_geometry_only_registry
    from .model_preparation_faceted_step import validate_faceted_derivative
    from .model_preparation_geometry import prepare_geometry, readback_geometry, _native_inventory
    from .units import set_native_length_unit

    _require(descriptor.get("kind") == "faceted_step_source_probe", "Unknown native import diagnostic")
    power=descriptor.get("construction_scale_power",0)
    native_extent=descriptor.get("native_model_extent")
    _require(native_extent is None or type(native_extent) is int and native_extent==100 and power==0,
             "Native extent100 cannot mix construction conditioning")
    _require(type(power) is int and power in (0,8),"Unknown reversible construction conditioning")
    _require(component_probe_strategy in ("clipboard_clone","native_duplicate_translate") and
             (power==8 or component_probe_strategy=="clipboard_clone"),"Unsupported faceted component probe strategy")
    probe_options=({"component_probe_strategy":component_probe_strategy} if component_probe_strategy!="clipboard_clone" else {})
    target = Path(project_path)
    _require(target.is_absolute() and target.suffix.lower() == ".aedt" and not target.exists(),
             "Diagnostic native target must be new, absolute and .aedt")
    no_reparse(target)
    _require(not list(hfss.modeler.object_names), "Diagnostic requires an empty native design")
    if delivery_path:
        destination = Path(delivery_path)
        _require(destination.is_absolute() and destination.suffix.lower() == ".aedt" and not destination.exists(),
                 "Retained diagnostic target must be new, absolute and .aedt")
        no_reparse(destination)
    assets = [a for a in canonical["geometry_assets"] if a["asset_id"] == descriptor["asset_id"]]
    _require(len(assets) == 1 and assets[0]["format"] == "stl", "One explicit original STL asset is required")
    asset = assets[0]
    original = Path(asset_paths[asset["path"]])
    step = contained(runtime, descriptor["step_path"])
    if progress:
        progress("validate_lossless_faceted_derivative")
    proof = validate_faceted_derivative(original, step,
        conversion_receipt_path=contained(runtime, descriptor["conversion_receipt_path"]),
        facet_evidence_path=contained(runtime, descriptor["facet_evidence_path"]),
        independent_schema_receipt_path=contained(runtime, descriptor["schema_receipt_path"]),
        source_authority_path=asset["path"],**({"construction_scale_power":power} if power else {}))
    if power:
        _require(asset["material_role"]=="conductive_pla" and asset["model"] is True and
                 proof.get("construction_scale_power")==8 and proof.get("source_to_construction_scale")==256
                 and proof.get("construction_to_source_scale")==0.00390625 and proof.get("required_native_model_extent")==10000,
                 "Conditioning requires the exact source-bound power8 modeled conductive-PLA proof")
        _require(max(abs(value)*256 for row in proof["source_components"] for corner in row["bounds_mm"] for value in corner)<50000,
                 "Conditioned source exceeds the native 50000 model-unit coordinate limit")
    if native_extent:
        _require(asset["material_role"]=="conductive_pla" and asset["model"] is True,"Extent100 requires modeled conductive PLA")
        for component in proof["source_components"]:
            bounds=component["bounds_mm"];matrix=asset["transform_matrix4x4"]
            for x in bounds[0][0],bounds[1][0]:
                for y in bounds[0][1],bounds[1][1]:
                    for z in bounds[0][2],bounds[1][2]:
                        point=[x,y,z]
                        installed=[sum(matrix[i][j]*point[j] for j in range(3))+matrix[i][3] for i in range(3)]
                        _require(all(math.isfinite(value) and abs(value)<500 for value in point+installed),
                                 "Extent100 source or installed coordinates exceed native ±500 limit")
    view = deepcopy(canonical)
    view["geometry_assets"] = [deepcopy(asset)]
    view["control_geometry"] = []
    view["materials"] = {role: deepcopy(canonical["materials"][role]) for role in (asset["material_role"], "air")}
    # The selected asset retains its original role and exact installed matrix.
    # This internal view is never presented as the complete campaign canonical.
    report = {"schema": "metaclaw.hfss.native-faceted-import-diagnostic/1",
        "case_id": "DIAG_FACETED_" + canonical["model_id"] + "_" + asset["asset_id"],
        "source_case_id": canonical["model_id"], "asset_id": asset["asset_id"],
        "preparation_scope": "support_geometry_import_diagnostic", "diagnostic_only": True,
        "excluded_from_campaign_project_index": True, "accepted": False,
        "native_import_admitted_for_campaign": False, "native_full_facet_equivalence_verified": False,
        "full_contract_verified": False, "qualified": False, "authorizations": dict(AUTHORIZATIONS),
        "analyze_calls": 0, "solved": False, "converged": False, "scientifically_validated": False,
        "static_derivative_validation": proof, "native_created": False, "native_saved": False,
        "native_reopened": False, "project_path": str(project_path)}
    if power:
        report.update(construction_scale_power=8,source_to_construction_scale=256,
            construction_to_source_scale=0.00390625,conditioning_state="native_import_not_started",
            canonical_assembly_transform=deepcopy(asset["transform_matrix4x4"]),canonical_transform_applied_by_conditioner=False,
            direct_native_coordinate_captures={},component_probe_strategy=component_probe_strategy)
    if native_extent:
        report.update(native_model_extent_requested=100,native_extent_parameter_status="unverified",
            native_extent_parameter_classification="exploratory observed installed literal; success requires saved native readback",
            native_extent_observations={},direct_native_coordinate_captures={},construction_scale_power=0,
            native_inverse_scale_call_count=0,component_probe_strategy="clipboard_clone")
    def observe_extent(app,label,expected,*,save=True,path=None):
        from .model_preparation_saved_attributes import saved_attribute_context
        from .model_preparation_em import _one
        if save:
            path=Path(project_path).parent/(label+".aedt")
            _require(not path.exists() and app.save_project(str(path)) is True and path.is_file(),"Fresh native extent checkpoint failed")
        context=saved_attribute_context(app,path)
        values=_one(_one(context["design"],"ModelSetup"),"GeometryCore")["values"]
        observation={"units":values.get("Units"),"model_extent":values.get("ModelExtents"),
            "saved_project_path":str(context.get("project_path",path)),"design_name":context["design_name"],
            "observation_source":"current design-bound saved native GeometryCore","native_setter_used_for_observation":False}
        report.setdefault("native_extent_observations",{})[label]=observation
        _require(values.get("Units")=="mm" and type(values.get("ModelExtents")) is int
                 and values["ModelExtents"] in (100,10000) and (expected is None or values["ModelExtents"]==expected),
                 f"Native model extent{expected} was not verified/preserved at {label}")
        return observation
    def apply_extent(app,label):
        app.modeler.oeditor.SetModelUnits(["NAME:Units Parameter","Units:=","mm","Rescale:=",False,"Max Model Extent:=",100])
        report.setdefault("native_extent_parameter_invocations",[]).append({"phase":label,"value":100,"value_type":"int"})
    def capture(app,names,label,frame):
        if progress:progress("direct_native_coordinate_capture_"+label)
        try:
            result=_capture_native_coordinates(app,names,target.parent/"native-coordinate-captures"/(label+".jsonl"),phase=label,frame=frame)
        except BaseException as error:
            report["direct_native_coordinate_captures"][label]=getattr(error,"hfss_direct_coordinate_capture",{"error":str(error),"complete":False})
            raise
        report["direct_native_coordinate_captures"][label]=result
        return result
    try:
        set_native_length_unit(hfss.modeler, "mm")
        if native_extent:
            _require(not _native_inventory(hfss),"Native extent capability probe requires a completely empty design")
            report["empty_extent_capability_registry"]=_verify_geometry_only_registry(hfss)
            if progress:progress("empty_native_extent100_capability")
            report["native_extent_parameter_invoked"]={"native_method":"SetModelUnits","Units":"mm","Rescale":False,
                "parameter_literal":"Max Model Extent","value":100,"value_type":"int","observed_success":False}
            apply_extent(hfss,"empty-capability")
            observe_extent(hfss,"extent-after-exploratory-parameter",100)
            report["native_extent_parameter_invoked"]["observed_success"]=True
            hfss.modeler.model_units="mm"
            standard=observe_extent(hfss,"extent-after-standard-same-mm-setter",None)
            report["standard_same_mm_setter_preserved_extent100"]=standard["model_extent"]==100
            report["native_extent_parameter_status"]="explicit100_verified_reapply_after_unit_setters_required"
        def importer(target, node, source, import_options):
            _require(Path(source).resolve() == original.resolve() and node["id"] == asset["asset_id"],
                     "Lossless derivative callback source identity differs")
            _require(import_options.get("healing") is False and import_options.get("reduce_stl") is False
                     and import_options.get("merge_planar_faces") is False
                     and import_options.get("input_file_unit") == "mm", "Original STL import policy differs")
            if power or native_extent:
                _require(target.modeler.set_working_coordinate_system("Global") is True and
                         target.modeler.oeditor.GetActiveCoordinateSystem()=="Global","Detailed import WCS is not Global")
            if power:
                from .model_preparation_saved_attributes import saved_attribute_context
                from .model_preparation_em import _one
                checkpoint=Path(project_path).parent/"native-options-before-import.aedt"
                _require(not checkpoint.exists() and target.save_project(str(checkpoint)) is True
                         and checkpoint.is_file(),"Fresh native modeler-options checkpoint failed")
                context=saved_attribute_context(target,checkpoint)
                options=_one(_one(context["design"],"ModelSetup"),"GeometryCore")["values"]
                _require(options.get("Units")=="mm" and type(options.get("ModelExtents")) is int
                         and options["ModelExtents"]==10000,"Power8 requires actual saved default native model extent10000")
                report["native_modeler_options"]={"units":options["Units"],"model_extent":options["ModelExtents"],
                    "saved_project_path":str(checkpoint),"design_name":context["design_name"],
                    "observation_source":"current native SaveAs after unit setters; GeometryCore",
                    "native_extent_override_applied":False}
            if native_extent:
                apply_extent(target,"immediately-before-import-after-unit-setters")
                observe_extent(target,"extent-before-import-after-unit-setters",100)
            before = _native_inventory(target)
            started = time.monotonic()
            if power:report["conditioning_state"]="construction_scale256_native_import"
            if progress:
                progress("native_exact_faceted_step_import")
            result = target.modeler.import_3d_cad(str(step), healing=False, merge_planar_faces=False)
            _require(result is not False and result is not None, "Native derivative STEP import failed")
            import_seconds = time.monotonic() - started
            after = _native_inventory(target)
            names = [name for name in after if name not in before]
            # Capture actual translator output before either strict gate. A
            # rejected import must remain diagnosable without a second launch.
            bodies=[]
            for name in names:
                row={"name":name,"native_type":after[name]}
                try:row["native_face_count"]=len(target.modeler.oeditor.GetFaceIDs(name))
                except Exception as observation_error:row["face_count_error"]=str(observation_error)
                try:row["native_volume_return"]=str(target.modeler.oeditor.GetObjectVolume(name))
                except Exception as observation_error:row["volume_error"]=str(observation_error)
                bodies.append(row)
            faces=(sum(row["native_face_count"] for row in bodies)
                   if all("native_face_count" in row for row in bodies) else None)
            report["native_derivative_import_observation"] = {
                "native_inventory_before":before,"native_inventory_after":after,"native_bodies":bodies,
                "native_object_names": names, "native_face_count": faces,
                "expected_face_count": proof["expected_native_topology_counts"]["face_count"],
                "native_import_seconds":import_seconds,
                "native_facet_count_matches": faces == proof["expected_native_topology_counts"]["face_count"],
                "source_coordinate_frame": True, "installed_transform_applied": False,
                "admitted": False}
            if power:
                report["native_derivative_import_observation"].update(source_coordinate_frame=False,
                    construction_coordinate_frame=True,construction_scale_power=8)
                _require(target.modeler.set_working_coordinate_system("Global") is True and
                         target.modeler.oeditor.GetActiveCoordinateSystem()=="Global","Native conditioning WCS is not Global")
                try:captured=capture(target,names,"before-inverse","construction_scale256")
                except BaseException:
                    if names and all(after[name]=="solid" for name in names) and faces==proof["expected_native_topology_counts"]["face_count"]:raise
                    captured=None
            if native_extent:
                _require(target.modeler.set_working_coordinate_system("Global") is True and
                         target.modeler.oeditor.GetActiveCoordinateSystem()=="Global","Extent100 capture WCS is not Global")
                try:capture(target,names,"post-import-source-identity","original_source_identity")
                except BaseException:
                    if names and all(after[name]=="solid" for name in names) and faces==proof["expected_native_topology_counts"]["face_count"]:raise
            _require(names and all(after[name] == "solid" for name in names), "Native derivative must import every body as solid")
            _require(faces == proof["expected_native_topology_counts"]["face_count"],
                     "Native derivative import changed the complete original triangular-face count")
            if power:
                counts=proof["expected_native_topology_counts"]
                _require(captured["body_count"]==counts["solid_count"],"Native conditioned solid count differs")
                _require(captured["closed_two_face_shell"],"Native conditioned incidence is not a closed two-face shell")
                _require(captured["vertex_count"]==counts["vertex_count"] and captured["edge_count"]==counts["edge_count"],
                         "Native conditioned complete vertex/edge topology differs")
                components=proof["source_components"]
                expected_bounds=[[min(row["bounds_mm"][0][i] for row in components) for i in range(3)],
                                 [max(row["bounds_mm"][1][i] for row in components) for i in range(3)]]
                _require(all(abs(captured["vertex_bounds_mm"][j][i]-expected_bounds[j][i]*256)<=asset["bounds_tolerance_mm"]*256
                             for j in range(2) for i in range(3)),"Native conditioned import did not retain its explicit construction bounds")
                _require(math.isclose(captured["native_volume_sum_mm3"],sum(row["volume_mm3"] for row in components)*256**3,
                    rel_tol=asset["volume_relative_tolerance"],abs_tol=1e-6*256**3),"Native conditioned import volume differs")
                report["conditioning_state"]="inverse_scale_attempted"
                report["native_inverse_scale_invocation_attempts"]=1
                if progress:progress("native_exact_inverse_conditioning_scale")
                scale_result=target.modeler.scale(names,x=0.00390625,y=0.00390625,z=0.00390625)
                report["native_inverse_scale_api_returned_true"]=scale_result is True
                _require(scale_result is True,
                         "Native exact inverse conditioning scale call failed")
                report["conditioning_state"]="inverse_scale_returned_geometry_unverified"
                _require(_native_inventory(target)==after,"Native inverse scale changed complete object inventory")
                restored=capture(target,names,"after-inverse","original_source_identity")
                _require(all(restored[key]==captured[key] for key in ("vertex_count","edge_count","face_count","body_count")),
                         "Native inverse scale changed the complete facet topology")
                _require(restored["closed_two_face_shell"],"Native inverse scale lost closed source incidence")
                _require(all(abs(restored["vertex_bounds_mm"][j][i]-expected_bounds[j][i])<=asset["bounds_tolerance_mm"]
                             for j in range(2) for i in range(3)),"Native inverse scale did not restore original physical bounds")
                observed_volume=sum(float(target.modeler.oeditor.GetObjectVolume(name)) for name in names)
                _require(math.isclose(observed_volume,sum(row["volume_mm3"] for row in components),
                    rel_tol=asset["volume_relative_tolerance"],abs_tol=1e-6),"Native inverse scale did not restore original source volume")
                report.update(conditioning_state="original_source_identity_restored_before_canonical_placement",
                    native_inverse_scale_call_count=1,native_inverse_scale_wcs="Global",native_inverse_scale_bounds_mm=restored["vertex_bounds_mm"],
                    native_inverse_scale_volume_mm3=observed_volume)
            observation = {"verified": True, "assignment": names, "actual_native_format": "step",
                "source_format": "stl", "source_stl_path": str(original), "actual_step_path": str(step),
                "static_oriented_facet_identity_verified": True, "source_remains_authority": True,
                "repair_merge_decimate_seal_applied": False, "native_face_count": faces,
                "native_import_seconds": import_seconds,
                "callback_verification_seconds":time.monotonic()-started-import_seconds,
                "native_full_facet_equivalence_verified": False}
            if power:observation.update(construction_scale_power=8,source_to_construction_scale=256,
                construction_to_source_scale=0.00390625,native_inverse_scale_call_count=1,
                inverse_native_scale_before_canonical_placement=True)
            report["native_derivative_import"] = observation
            if native_extent:report["source_import_gate_returned"]=True
            return observation
        report["construction_geometry"] = prepare_geometry(hfss, view, backend=backend,
            asset_paths=asset_paths, native_importer=importer,**probe_options)
        if power:report["conditioning_state"]="canonical_assembly_placement_completed"
        if native_extent:report["native_extent_geometry_state"]="canonical_assembly_placement_completed"
        report["native_created"] = True
        _verify_geometry_only_registry(hfss)
        names = [name for a in report["construction_geometry"]["asset_mapping"]["assets"] for name in a["object_names"]]
        def verify_face_count(app):
            observed = sum(len(app.modeler.oeditor.GetFaceIDs(name)) for name in names)
            _require(observed == proof["expected_native_topology_counts"]["face_count"],
                     "Native reopened diagnostic changed the full original facet count")
            return observed
        def export(app, label):
            directory = Path(project_path).parent / "native-geometry-exports"
            directory.mkdir(exist_ok=True)
            path = directory / (label + ".step")
            _require(not path.exists(), "Refusing to overwrite a native geometry diagnostic export")
            _require(app.modeler.export_3d_model(file_name=label, file_path=str(directory), file_format=".step",
                     assignment_to_export=names) is True, "Independent native geometry export failed")
            _require(path.is_file() and path.stat().st_size > 0, "Independent native geometry export is empty")
            return {"path": str(path), "size_bytes": path.stat().st_size,
                    "all_imported_objects": names, "source_asset_transform": asset["transform_matrix4x4"],
                    "full_facet_comparison_pending": True}
        report["native_export_before_save"] = export(hfss, "before-save")
        _require(not target.exists() and hfss.save_project(str(target)) is True and target.is_file()
                 and target.stat().st_size > 0, "Diagnostic native save failed")
        report.update(native_saved=True, project_bytes=target.stat().st_size)
        design = hfss.odesign.GetName()
        name = hfss.oproject.GetName()
        desktop.odesktop.CloseProject(name)
        _require(name not in list(desktop.odesktop.GetProjectList()), "Diagnostic native project did not close")
        report["native_closed_before_reopen"] = True
        reopened = desktop.odesktop.OpenProject(str(target))
        _require(reopened is not None, "Diagnostic native project did not reopen")
        reopened_name = reopened.GetName()
        app = _bind_hfss(hfss_factory, desktop, reopened_name, design)
        _require(app is not hfss and app.odesign.GetName() == design and app.oproject.GetName() == reopened_name,
                 "Diagnostic fresh reopened wrapper identity differs")
        report["reopened_native_project_path"] = _require_project_path(app, target)
        report["reopened_geometry"] = readback_geometry(app, view, report["construction_geometry"]["asset_mapping"], backend=backend,**probe_options)
        _require(not report["reopened_geometry"]["unmapped_native_objects"],
                 "Diagnostic contains unexpected native objects outside the complete source mapping")
        _verify_geometry_only_registry(app)
        report["reopened_native_face_count"] = verify_face_count(app)
        report["native_reopened"] = True
        if native_extent:observe_extent(app,"extent-fresh-working-reopen",100,save=False,path=target)
        if power or native_extent:capture(app,names,"after-reopen","canonical_installed_pose")
        report["native_export_after_reopen"] = export(app, "after-reopen")
        if delivery_path:
            destination.parent.mkdir(parents=True, exist_ok=True)
            _require(app.save_project(str(destination)) is True and destination.is_file()
                     and destination.stat().st_size > 0, "Retained diagnostic save failed")
            report.update(retained_native_saved=True, retained_project_path=str(destination), retained_project_bytes=destination.stat().st_size)
            name = app.oproject.GetName()
            desktop.odesktop.CloseProject(name)
            _require(name not in list(desktop.odesktop.GetProjectList()), "Retained diagnostic SaveAs project did not close")
            final_project = desktop.odesktop.OpenProject(str(destination))
            _require(final_project is not None, "Retained diagnostic did not reopen")
            final_name = final_project.GetName()
            final = _bind_hfss(hfss_factory, desktop, final_name, design)
            _require(final is not app and final is not hfss and final.odesign.GetName() == design
                     and final.oproject.GetName() == final_name, "Retained diagnostic fresh wrapper identity differs")
            report["retained_native_project_path"] = _require_project_path(final, destination)
            report["retained_geometry"] = readback_geometry(final, view, report["construction_geometry"]["asset_mapping"], backend=backend,**probe_options)
            _require(not report["retained_geometry"]["unmapped_native_objects"],
                     "Retained diagnostic contains unexpected native objects outside the complete source mapping")
            _verify_geometry_only_registry(final)
            report["retained_native_face_count"] = verify_face_count(final)
            if native_extent:observe_extent(final,"extent-fresh-retained-reopen",100,save=False,path=destination)
            if power or native_extent:capture(final,names,"retained-reopen","canonical_installed_pose")
            report["native_export_retained_reopen"] = export(final, "retained-reopen")
            report["retained_native_reopen_verified"] = True
            name = final.oproject.GetName()
        else:
            name = app.oproject.GetName()
        desktop.odesktop.CloseProject(name)
        _require(name not in list(desktop.odesktop.GetProjectList()), "Diagnostic reopened project did not close")
        report.update(accepted=True, status="support_import_saved_reopened_metadata_verified",
                      reopened_project_closed=True)
        return report
    except BaseException as error:
        report.update(error=str(error), status="support_import_diagnostic_failed")
        if power:report["failure_conditioning_state"]=report["conditioning_state"]
        try:
            report["native_messages_after_failure"] = list(desktop.odesktop.GetMessages("", "", 0))[-200:]
        except BaseException:
            pass
        try:
            if list(hfss.modeler.object_names):
                partial = target.with_name("partial-import-diagnostic.aedt")
                _require(not partial.exists(), "Partial diagnostic checkpoint already exists")
                report["partial_native_saved"] = (hfss.save_project(str(partial)) is True
                    and partial.is_file() and partial.stat().st_size > 0)
                report["partial_native_project_path"] = str(partial)
                report["partial_native_reopen_verified"] = False
        except BaseException as checkpoint_error:
            report["partial_checkpoint_error"] = str(checkpoint_error)
        try:
            inventory=_native_inventory(hfss)
            names=list(inventory)
            if names:
                directory=target.parent/"native-geometry-exports"
                directory.mkdir(exist_ok=True)
                path=directory/"failed-native-import.step"
                record={"path":str(path),"native_inventory":inventory,"all_imported_objects":names,
                    "admitted":False,"full_facet_comparison_performed":False,"exported":False,
                    "native_reopened_verified":False,"expected_installed_transform":asset["transform_matrix4x4"]}
                if power:
                    record.update(conditioning_state=report["conditioning_state"],
                        actual_export_frame={"construction_scale256_native_import":"construction_scale256",
                            "original_source_identity_restored_before_canonical_placement":"original_source_identity",
                            "canonical_assembly_placement_completed":"canonical_installed_pose"}.get(report["conditioning_state"],"unverified"),
                        inverse_scale_count_recorded=report.get("native_inverse_scale_call_count",0))
                if native_extent:
                    record.update(native_model_extent=100,actual_export_frame=("canonical_installed_pose"
                        if report.get("construction_geometry") else "original_source_identity"
                        if not report.get("source_import_gate_returned") else "unverified_partial_construction"))
                report["failed_native_geometry_export"]=record
                _require(not path.exists(),"Refusing to overwrite failed native geometry evidence")
                _require(hfss.modeler.export_3d_model(file_name=path.stem,file_path=str(directory),file_format=".step",
                    assignment_to_export=names) is True,"Failed native diagnostic geometry could not export")
                _require(path.is_file() and path.stat().st_size>0,"Failed native diagnostic export is empty")
                record.update(exported=True,size_bytes=path.stat().st_size)
        except BaseException as export_error:
            report["failure_geometry_export_error"]=str(export_error)
        error.preparation_receipt = report
        raise
