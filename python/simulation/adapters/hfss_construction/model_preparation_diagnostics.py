"""No-solve normalization controls in an already owned periodic-empty Desktop.

No launch, attach, mesh, analysis, field evaluation, or scientific admission is
implemented. The caller keeps the global preparation-only native call fence.
Saved diagnostic copies are explicitly outside the campaign project index.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
from typing import Any, Mapping

from . import data_protocol
from .model_preparation_em import (REGION_NAME, _one, _descendants, _saved_vector,
                                   _select_region_faces, floquet_port_arguments,
                                   saved_blocks, validate_mode_roster)


SCHEMA = "metaclaw.hfss.floquet-normalization-diagnostic/1"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("Floquet normalization diagnostic: " + message)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _project_ports(path: Path, canonical: Mapping[str, Any]) -> dict[str, Any]:
    spec=canonical["original_spec"]
    modes=validate_mode_roster(canonical)
    tree=saved_blocks(path)
    boundary_roots=_descendants(tree,"BoundarySetup")
    require(len(boundary_roots)==1,"exactly one saved BoundarySetup required")
    boundaries=_one(boundary_roots[0],"Boundaries")
    observed={}
    for port_name in ("P1","P2"):
        port=_one(boundaries,port_name)
        values=port["values"]
        require(values.get("BoundType")=="Floquet Port" and values.get("NumModes")==len(modes),"saved port type/count mismatch")
        table=_one(port,"ModesList")["children"]
        definitions=_one(port,"Modes")["children"]
        require(len(table)==len(definitions)==len(modes),"saved ordered mode table truncated")
        ordered=[]
        normalization_modes=[]
        for index,(actual,requested,definition) in enumerate(zip(table,modes,definitions),1):
            fields=actual["values"]
            require(actual["name"]=="Mode" and fields.get("ModeNumber")==index and fields.get("IndexM")==requested["m"] and
                    fields.get("IndexN")==requested["n"] and fields.get("PolarizationState")==requested["polarization"] and
                    fields.get("AffectsRefinement")==requested["affects_refinement"],"ordered modal basis/refinement drift")
            require(definition["name"]==f"Mode{index}" and definition["values"].get("ModeNum")==index and
                    definition["values"].get("CharImp")=="Zpi" and definition["values"].get("UseIntLine") is False,
                    "saved modal characteristic-impedance definition drift")
            ordered.append({key:fields[key] for key in ("ModeNumber","IndexM","IndexN","PolarizationState","AffectsRefinement")})
            normalization_modes.append({"mode":index,"properties":{key:value for key,value in definition["values"].items()
                                        if "renorm" in key.casefold() or key in ("Impedance","CharImp")}})
        invariant={"ID":values.get("ID"),"faces":values.get("Faces"),"mode_count":values.get("NumModes"),
                   "DoDeembed":values.get("DoDeembed"),"DeembedDist":values.get("DeembedDist"),
                   "PhaseDelay":values.get("PhaseDelay"),"Phi":values.get("Phi"),"Theta":values.get("Theta"),
                   "ordered_modes":ordered,
                   "ordered_lattice_vectors_mm":[_saved_vector(_one(port,name)) for name in ("LatticeAVector","LatticeBVector")]}
        require(type(invariant["ID"]) is int and isinstance(invariant["faces"],list) and len(invariant["faces"])==1,
                "saved port identity/face unavailable")
        require(values.get("PhaseDelay")=="UseScanAngle" and values.get("Phi")==values.get("Theta")=="0deg",
                "saved zero-scan convention changed")
        observed[port_name]={"invariant":invariant,
                             "normalization":{"port_properties":{key:value for key,value in values.items()
                                  if "renorm" in key.casefold() or key in ("Impedance","ReporterFilter","ShowReporterFilter")},
                                  "mode_properties":normalization_modes}}
    globals_=_one(boundary_roots[0],"GlobalBoundData")["values"]
    return {"ports":observed,"global_normalization_properties":{key:value for key,value in globals_.items()
                      if "renorm" in key.casefold() or "impedance" in key.casefold()},
            "native_units_from_caller":"mm","source_id":spec["model_id"]}


def compare_normalization_controls(initial_false: Mapping[str,Any], enabled_true: Mapping[str,Any],
                                    restored_false: Mapping[str,Any]) -> dict[str,Any]:
    """Classify actual serialization differences without guessing omitted flags."""
    for port in ("P1","P2"):
        require(initial_false["ports"][port]["invariant"]==enabled_true["ports"][port]["invariant"]==restored_false["ports"][port]["invariant"],
                "port ID/faces/lattice/deembedding/ordered modes changed during normalization control")
    def signature(value):
        return {"ports":{name:value["ports"][name]["normalization"] for name in ("P1","P2")},
                "global":value["global_normalization_properties"]}
    initial,enabled,restored=map(signature,(initial_false,enabled_true,restored_false))
    require(initial==restored,"restored canonical False normalization differs from initial False")
    observable=initial!=enabled
    return {"invariants_unchanged":True,"canonical_false_restored":True,
            "normalization_serialization_effect_observed":observable,
            "classification":"serialized_control_difference_observed" if observable else "setter_accepted_but_serialization_unobservable_or_ignored",
            "true_flag_ignored_is_proven":False,
            "omitted_fields_interpreted_as_false":False,
            "initial_false_signature":initial,"enabled_true_signature":enabled,"restored_false_signature":restored,
            "physical_normalization_qualified":False,"global_xy_basis_phase_qualified":False}


def probe_floquet_normalization(hfss: Any,canonical: Mapping[str,Any],output_dir: str | Path) -> dict[str,Any]:
    """Save False/True/restored-False controls on one caller-owned empty model.

    ``save_project()`` saves the current canonical project without changing its
    name/path. Each successful native save is copied to a create-once diagnostic
    path, then independently parsed. The original canonical False port contract
    is restored in ``finally`` even if a diagnostic setter/save/readback fails.
    """
    require(canonical.get("control",{}).get("kind")=="periodic_empty","only periodic_empty control may be probed")
    require(canonical.get("geometry_assets")==[] and canonical.get("control_geometry")==[],"empty control must contain no physical material assets")
    spec=canonical.get("original_spec",{})
    require(spec.get("model_kind")=="two_sided_unbacked_periodic_screen" and spec.get("target",{}).get("analyze_calls_required")==0,
            "exact preparation-only periodic model required")
    require(str(hfss.modeler.model_units).casefold()=="mm","caller model units must be mm")
    root=Path(output_dir)
    require(root.is_absolute() and not root.is_symlink(),"absolute non-symlink diagnostic root required")
    if root.exists():require(root.is_dir() and not any(root.iterdir()),"diagnostic output directory must be empty")
    else:root.mkdir(parents=True)
    project=Path(hfss.project_file)
    require(project.is_absolute() and project.is_file() and project.suffix.casefold()==".aedt","existing owned native project path required")
    bounds=[-spec["geometry"]["lx_mm"]/2,-spec["geometry"]["ly_mm"]/2,spec["ports"]["P2_z_mm"],
             spec["geometry"]["lx_mm"]/2,spec["geometry"]["ly_mm"]/2,spec["ports"]["P1_z_mm"]]
    faces=_select_region_faces(hfss.modeler[REGION_NAME],bounds)
    report={"schema":SCHEMA,"encoding":data_protocol.ENCODING,"created_at":_utc(),
            "case_id":canonical["model_id"],"diagnostic_only":True,"excluded_from_campaign_project_index":True,
            "canonical_project_path":str(project),"native_launch_or_attach_performed":False,"analyze_calls":0,
            "caller_owned_v242_session_required":True,"native_field_evaluation_performed":False,
            "stages":[],"restoration_errors":[],"diagnostic_completed":False,"canonical_false_restored":False,
            "qualified":False,"authorizations":dict(canonical["authorizations"])}
    observations={}
    def edit(renormalize,stage,collect_errors=False):
        successful=True
        for name,side in (("P1","max"),("P2","min")):
            try:
                arguments=floquet_port_arguments(canonical,name,faces["z_"+side],editing=True)
                arguments[arguments.index("RenormalizeAllTerminals:=")+1]=renormalize
                hfss.oboundary.EditFloquetPort(name,arguments)
                report["stages"].append({"stage":stage,"operation":"EditFloquetPort","port":name,"requested_renormalize_all_terminals":renormalize,"returned_without_exception":True})
            except Exception as exc:
                successful=False
                detail={"stage":stage,"operation":"EditFloquetPort","port":name,"error":type(exc).__name__+": "+str(exc)}
                report["stages"].append(detail)
                if collect_errors:report["restoration_errors"].append(detail)
                else:raise
        return successful
    def save(stage,filename,requested):
        require(hfss.save_project() is True,"native save did not return True for "+stage)
        require(Path(hfss.project_file)==project,"diagnostic changed canonical project identity/path")
        target=root/filename
        require(not target.exists(),"refusing to overwrite a diagnostic project")
        shutil.copy2(project,target)
        require(target.is_file() and target.stat().st_size>0,"saved diagnostic native copy is empty")
        observed=_project_ports(target,canonical)
        report["stages"].append({"stage":stage,"operation":"native_save_and_independent_saved_readback",
                                 "requested_renormalize_all_terminals":requested,"path":str(target),"size_bytes":target.stat().st_size,
                                 "saved_port_readback":observed})
        observations[stage]=observed
    try:
        edit(False,"initial_false")
        save("initial_false","initial-false.aedt",False)
        edit(True,"enabled_true")
        save("enabled_true","enabled-true.aedt",True)
        report["diagnostic_completed"]=True
    except Exception as exc:
        report["diagnostic_error"]={"type":type(exc).__name__,"message":str(exc)}
    finally:
        try:
            restored=edit(False,"restored_false",collect_errors=True)
        except Exception as exc:
            restored=False
            report["restoration_errors"].append({"operation":"restore_canonical_false","error":type(exc).__name__+": "+str(exc)})
        try:
            save("restored_false","restored-false.aedt",False)
            if "initial_false" in observations:
                comparison=compare_normalization_controls(observations["initial_false"],observations["initial_false"],observations["restored_false"])
                report["restoration_saved_readback_matches_initial_false"]=comparison["canonical_false_restored"]
                report["canonical_false_restored"]=restored and comparison["canonical_false_restored"]
            else:
                report["canonical_false_restored"]=False
                report["restoration_saved_readback_matches_initial_false"]=False
        except Exception as exc:
            report["restoration_errors"].append({"operation":"save_and_verify_restored_false","error":type(exc).__name__+": "+str(exc)})
    if all(key in observations for key in ("initial_false","enabled_true","restored_false")):
        try:
            report["comparison"]=compare_normalization_controls(observations["initial_false"],observations["enabled_true"],observations["restored_false"])
        except Exception as exc:
            report["comparison_error"]={"type":type(exc).__name__,"message":str(exc)}
            report["canonical_false_restored"]=False
    report["finished_at"]=_utc()
    report["native_preparation_ready_from_diagnostic"]=False
    report["evidence_path"]=str(root/"normalization-diagnostic.yaml")
    with Path(report["evidence_path"]).open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(data_protocol.dumps(report,sort_keys=True))
    return report
