"""Native design Notes retaining an exact, explicitly blocked EM request.

Only the documented v242 EditNotes setter is used. Notes cannot create ports,
setups or physics. The owned transaction must save/close/freshly reopen, verify
geometry independently, then compare the actual saved Notes and empty EM
registry. No Desktop launch, solve, project save or process control lives here.
"""
from __future__ import annotations

import base64
from copy import deepcopy
import json
from pathlib import Path
import re

from . import model_preparation_em as em
from .model_preparation_contract import validate_preparation_contract


SCHEMA="metaclaw.hfss.blocked-draft-request-metadata/1"
BEGIN="METACLAW_BLOCKED_DRAFT_REQUEST_BEGIN_V1"
END="METACLAW_BLOCKED_DRAFT_REQUEST_END_V1"
MAX_NOTES_BYTES=4*1024**2
MAX_PROJECT_TEXT_SCAN_BYTES=64*1024**2


def require(ok,message):
    if not ok:raise ValueError("HFSS blocked-draft metadata: "+message)


def source_geometry_records(canonical,asset_mapping):
    """Bind expected source roles to the already constructed complete names."""
    from .model_preparation_geometry import _native_material_name
    source=canonical["geometry_assets"];mapped=asset_mapping["assets"]
    require([row["asset_id"] for row in mapped]==[row["asset_id"] for row in source],"ordered asset mapping differs")
    records=[];seen=set()
    for asset,binding in zip(source,mapped):
        names=binding["object_names"]
        require(isinstance(names,list) and bool(names),"native object names missing from the source asset mapping")
        for name in names:
            require(isinstance(name,str) and name and name not in seen,"duplicate or invalid mapped native name")
            seen.add(name)
            records.append({"name":name,"material":_native_material_name(asset["material_role"],pending=not asset["model"]),
                            "model":asset["model"],"solve_inside":asset["solve_inside"]})
    return records


def blocked_draft_request(canonical,asset_mapping):
    """Pure complete request metadata; all native-setup completion claims false."""
    validate_preparation_contract(canonical)
    assessment=em.assess_v242_em_support(canonical)
    require(em._periodic(canonical) and assessment["complete_em_setup_supported"] is False and
            assessment["requested_floquet_modes_per_port"]>em.V242_FLOQUET_MODE_LIMIT,
            "only a complete periodic request blocked by the exact v242 mode cap is supported")
    spec=em._spec(canonical);modes=em.validate_mode_roster(canonical)
    records=source_geometry_records(canonical,asset_mapping)
    flags=em._source_geometry_flags(records);fields=em.field_definition_plan();outputs=em.output_plan(canonical)
    return {"schema":SCHEMA,"case_id":canonical["model_id"],"status":"geometry_only_blocked_native_floquet_limit",
        "geometry_role_binding_scope":"source role expectations bound to existing constructed object names; geometry verification remains separate",
        "geometry_records":records,"native_release":"2024.2","native_floquet_mode_limit_per_port":em.V242_FLOQUET_MODE_LIMIT,
        "requested_mode_count_per_port":len(modes),"requested_mode_rosters":{"P1":deepcopy(modes),"P2":deepcopy(modes)},
        "native_mode_roster_assigned":False,"native_ports_created":False,"native_setup_definitions_created":False,
        "setup_ready":False,"native_em_admission":assessment,"basis_phase_calibration_pending":True,
        "requested_definition_plan":{"region_bounds_mm":em.expected_region_bounds(canonical),
            "port_reference_and_normalization_requirements":deepcopy(spec["ports"]),
            "setup_properties":em.setup_properties(canonical),"sweep_properties":em.sweep_property_plan(canonical),
            "additional_adaptive_verification_frequencies_ghz":deepcopy(spec["study"].get("additional_adaptive_verification_frequencies_ghz",[])),
            "mesh_ladder_mm":deepcopy(spec["mesh"]["local_screen_edge_maxima_mm"]),
            "output_plan":outputs,"report_definitions":em.report_definition_plan(canonical,outputs),
            "field_definitions":fields,"physical_output_definitions":em.physical_output_plan(canonical,flags,fields)},
        "exact_canonical_request":deepcopy(canonical),"native_definition_scope":"Notes metadata only; requested definitions are not active EM objects",
        "analyze_authorized":False,"solve_requested":False,"qualified":False,"authorizations":deepcopy(canonical["authorizations"])}


def encode_blocked_draft_notes(request):
    require(request.get("schema")==SCHEMA and request.get("setup_ready") is False,"unsupported or solve-ready note payload")
    encoded=base64.b64encode(json.dumps(request,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("utf-8")).decode("ascii")
    modes=request["requested_mode_rosters"]["P1"]
    lines=[BEGIN,"GEOMETRY-ONLY NATIVE DRAFT. REQUESTED EM SETUP IS BLOCKED.",
        "Case: "+request["case_id"],f"Requested modes per port: {len(modes)}. Pinned v242 native maximum: 100.",
        "Native ports created: false. Native setup definitions created: false. Setup ready: false.",
        "No modes were truncated or substituted. Native global X/Y phasor binding remains pending.",
        "The following ordered requested roster applies identically to P1 and P2:"]
    lines.extend(f"{row['native_mode_index']}: m {row['m']}, n {row['n']}, polarization {row['polarization']}" for row in modes)
    lines.extend(["The exact canonical request and requested study/output definitions follow as base64 JSON.",
                  "These are retained requests, not active native physics or evaluated results.","REQUEST_JSON_BASE64: "+encoded,END])
    notes="\n".join(lines)
    require(len(notes.encode("utf-8"))<=MAX_NOTES_BYTES,"native Notes payload exceeds its explicit4MiB bound")
    return notes


def saved_model_notes(project_path):
    """Read actual native HFSSModel Notes CDATA, excluding appended CAD binaries."""
    with Path(project_path).open("rb") as stream:raw=stream.read(MAX_PROJECT_TEXT_SCAN_BYTES+1)
    match=re.search(rb"(?m)^\s*\$end 'AnsoftProject'\s*\r?$",raw)
    require(match is not None,"complete native project text was not found within64MiB")
    text=raw[:match.end()].decode("utf-8-sig",errors="strict")
    lines=iter(text.splitlines());stack=[];models=[];current=None
    for line in lines:
        value=line.strip()
        cdata=re.fullmatch(r"([A-Za-z_]\w*)=\$begin_cdata\$(.*)",value)
        if cdata:
            content=cdata[2]
            while "$end_cdata$" not in content:
                try:content+="\n"+next(lines)
                except StopIteration:raise ValueError("HFSS blocked-draft metadata: unterminated native Notes CDATA")
            body,tail=content.split("$end_cdata$",1)
            require(not tail.strip(),"unexpected trailing native CDATA content")
            if cdata[1]=="Notes" and stack and stack[-1]=="HFSSModel":
                require(current is not None and current["notes"] is None,"duplicate native design Notes")
                current["notes"]=body.strip()
            continue
        begin=re.fullmatch(r"\$begin '([^']+)'",value)
        end=re.fullmatch(r"\$end '([^']+)'",value)
        if begin:
            stack.append(begin[1])
            if begin[1]=="HFSSModel":
                require(current is None,"nested native HFSSModel")
                current={"name":None,"notes":None};models.append(current)
        elif end:
            require(stack and stack[-1]==end[1],"native project block nesting differs")
            if stack.pop()=="HFSSModel":current=None
        elif current is not None and stack[-1]=="HFSSModel":
            name=re.fullmatch(r"Name='([^']*)'",value)
            if name:require(current["name"] is None,"duplicate native design name");current["name"]=name[1]
            elif value in ("Notes=''",'Notes=""'):
                require(current["notes"] is None,"duplicate native design Notes");current["notes"]=""
    require(not stack and len(models)==1 and models[0]["name"]=="Model" and models[0]["notes"] is not None,
            "exactly one complete native HFSS Model design with Notes required")
    return models[0]["notes"]


def _empty_em_registry(hfss):
    boundary=hfss.odesign.GetModule("BoundarySetup");analysis=hfss.odesign.GetModule("AnalysisSetup")
    values={"boundaries":list(boundary.GetBoundaries()),"excitations":list(boundary.GetExcitations()),"setups":list(analysis.GetSetups())}
    require(all(not value for value in values.values()),"geometry-only blocked draft unexpectedly contains active EM definitions")
    return values


def _require_current_project(hfss,project_path):
    native=Path(hfss.oproject.GetPath())/(hfss.oproject.GetName()+".aedt")
    require(native.resolve()==Path(project_path).resolve() and str(hfss.odesign.GetName()).split(";")[-1]=="Model",
            "fresh native project/design identity differs from metadata source")


def write_blocked_draft_metadata(hfss,canonical,asset_mapping,*,existing_project_path=None):
    """Write metadata in an owned draft/copy. Existing nonempty Notes refuse."""
    request=blocked_draft_request(canonical,asset_mapping);notes=encode_blocked_draft_notes(request)
    require(str(hfss.odesign.GetName()).split(";")[-1]=="Model","current native design differs")
    registry=_empty_em_registry(hfss)
    if existing_project_path is not None:
        _require_current_project(hfss,existing_project_path)
        previous=saved_model_notes(existing_project_path)
        require(previous in ("",notes),"refusing to replace existing nonempty design Notes")
        if previous==notes:return {"schema":SCHEMA,"native_notes_written":False,"already_exact":True,
                                   "requested_mode_count_per_port":request["requested_mode_count_per_port"],"setup_ready":False}
    # Documented v242 scripting return is None; verification is the actual
    # saved Notes after the enclosing transaction's fresh native reopen.
    hfss.odesign.EditNotes(notes)
    return {"schema":SCHEMA,"native_notes_written":True,"saved_reopened_verified":False,"empty_em_registry":registry,
            "requested_mode_count_per_port":request["requested_mode_count_per_port"],"notes_utf8_bytes":len(notes.encode("utf-8")),
            "native_ports_created":False,"native_setup_definitions_created":False,"setup_ready":False,"qualified":False}


def verify_blocked_draft_metadata(hfss,canonical,asset_mapping,*,project_path):
    """Independent saved payload + fresh native path/design/empty registry check."""
    expected=blocked_draft_request(canonical,asset_mapping);notes=encode_blocked_draft_notes(expected)
    _require_current_project(hfss,project_path)
    actual=saved_model_notes(project_path)
    require(actual==notes,"native saved Notes changed, truncated or reordered the exact blocked request")
    encoded=next(line[len("REQUEST_JSON_BASE64: "):] for line in actual.splitlines() if line.startswith("REQUEST_JSON_BASE64: "))
    decoded=json.loads(base64.b64decode(encoded,validate=True).decode("utf-8"))
    require(decoded==expected,"native request JSON differs from the exact canonical and definition plans")
    registry=_empty_em_registry(hfss)
    return {"schema":SCHEMA,"verified":True,"scope":"native_saved_design_Notes_and_fresh_empty_EM_registry",
            "case_id":canonical["model_id"],"complete_requested_mode_rosters_verified":True,
            "requested_mode_count_per_port":expected["requested_mode_count_per_port"],"exact_canonical_request_verified":True,
            "requested_study_output_plans_verified":True,"empty_em_registry":registry,
            "native_mode_roster_assigned":False,"native_ports_created":False,"native_setup_definitions_created":False,
            "setup_ready":False,"qualified":False,"analyze_calls_performed_by_metadata_helper":0}
