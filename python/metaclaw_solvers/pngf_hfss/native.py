"""Pinned PyAEDT execution helpers; imports do not launch or check out licenses."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from .contract import POLICY, require

AEDT = Path(r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe")
LICENSE_CLIENT = Path(r"C:\Program Files\ANSYS Inc\v242\licensingclient\winx64\ansysli_util.exe")
SETUP = "HFSS_Verification"
SWEEP = "PNGF_Samples"


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def preflight() -> dict:
    """Read-only installation/ownership inventory; no license checkout or launch."""
    import psutil
    require(sys.version_info[:3] == (3,11,7), "Configured CPython 3.11.7 required")
    versions = {name: importlib.metadata.version(name) for name in ("pyaedt", "pythonnet")}
    require(versions == {"pyaedt":"1.0.1", "pythonnet":"3.1.0"}, "Pinned PyAEDT/pythonnet tuple required")
    require(AEDT.is_file() and LICENSE_CLIENT.is_file(), "Pinned AEDT 2024 R2 installation missing")
    existing = []
    for process in psutil.process_iter(["pid","name"]):
        if process.info["name"] and process.info["name"].casefold() in ("ansysedt.exe","hfsscomengine.exe"):
            existing.append({**process.info,"exe":process.exe(),"create_time":process.create_time()})
    return {"checkedAt":stamp(),"python":sys.executable,"pythonVersion":sys.version.split()[0],
            "packages":versions,"aedtExecutable":str(AEDT),"existingProcesses":existing,
            "licenseCheckoutPerformed":False,"launchPerformed":False}


def check_license() -> list[dict]:
    """Fresh dual positive checkouts; raw server output and credentials are not retained."""
    version = subprocess.run([str(LICENSE_CLIENT),"-version","short"],capture_output=True,text=True,timeout=45)
    require(version.returncode == 0 and "2024.2.0" in version.stdout+version.stderr and "Ansys Release 2024 R2" in version.stdout+version.stderr, "Wrong licensing client release")
    results = []
    for feature in ("electronics_desktop","elec_solve_hfss"):
        command = [str(LICENSE_CLIENT)]
        if os.environ.get("ANSYSLMD_LICENSE_FILE"):
            command += ["-prefsvr",os.environ["ANSYSLMD_LICENSE_FILE"]]
        command += ["-preffeat",feature,"-checkloop","1","-checkout",feature,"-wait","1"]
        try:
            done = subprocess.run(command,capture_output=True,text=True,timeout=45)
        except subprocess.TimeoutExpired:
            raise RuntimeError("Fresh licensing checkout exceeded 45 seconds") from None
        raw = done.stdout+"\n"+done.stderr
        accepted = done.returncode == 0 and bool(re.search(r"(?m)^\s*"+feature+r"\s+OUT\b",raw)) and bool(re.search(r"(?m)^\s*feature="+feature+r"\s*$",raw)) and not re.search(r"error:|checkout failed|license denied|not available|connection failed|handshake_error|host not found|timed out",raw,re.I)
        results.append({"feature":feature,"accepted":bool(accepted),"checkedAt":stamp(),"exitCode":done.returncode})
        require(accepted, "Fresh positive license checkout failed: "+feature)
    return results


def messages(h) -> list[str]:
    return ["global:"+str(value) for value in h.odesktop.GetMessages("","",2)] + ["scoped:"+str(value) for value in h.odesktop.GetMessages(h.project_name,h.design_name,2)]


def message_delta(before: list, after: list) -> list:
    remaining = Counter(before); fresh = []
    for item in after:
        if remaining[item]: remaining[item] -= 1
        else: fresh.append(item)
    return fresh


def capture_readback(h, root: Path, owned: dict, source_unchanged: bool) -> dict:
    def tree(node, depth):
        props = {name:node.GetPropValue(name) for name in node.GetPropNames()}
        return {"props":props,"children":{name:tree(node.GetChildObject(name),depth-1) for name in node.GetChildNames()} if depth>0 else {}}
    objects=[]
    for name in h.modeler.object_names:
        obj=h.modeler[name]
        objects.append({"name":name,"type":obj.object_type,"id":obj.id,"boundingBox":obj.bounding_box,
                        "material":obj.material_name,"solveInside":obj.solve_inside,
                        "faceIds":[face.id for face in obj.faces],"faceAreas":[face.area for face in obj.faces]})
    checkpoint = root/"native-saved.aedt"
    h.oproject.SaveAs(str(checkpoint),True)
    require(checkpoint.is_file() and checkpoint.stat().st_size > 0, "Native checkpoint missing")
    from ansys.aedt.core.internal.load_aedt_file import load_keyword_in_aedt_file
    validation = root/"design-validation.log"
    validation_return = h.validate_simple(str(validation))
    names=list(h.oanalysis.GetSetups())
    return {"schema":"metaclaw.pngf-aedt-native-readback/1", "errors":[],"ownedDesktop":owned,
            "sourceBytesUnchanged":source_unchanged,"units":h.modeler.model_units,"solutionType":h.solution_type,
            "nativeValidationReturn":validation_return,"nativeMessages":list(h.odesktop.GetMessages(h.project_name,h.design_name,2)),
            "nativeReportNames":list(h.oreportsetup.GetAllReportNames()),"objects":objects,
            "materials":{name:dict(h.materials[name]._props) for name in h.materials.material_keys if name.casefold().startswith("pngf")},
            "boundaries":[{"name":b.name,"type":b.type,"props":dict(b.props)} for b in h.boundaries],
            "setups":[{"name":s.name,"props":dict(s.props)} for s in h.setups],
            "fieldSetups":[{"name":s.name,"props":dict(s.props)} for s in h.field_setups],
            "excitations":list(h.excitation_names),
            "nativeBoundaryAssignments":{b.name:list(h.oboundary.GetBoundaryAssignment(b.name)) for b in h.boundaries},
            "nativeSetupNames":names,"nativeSweepNames":{name:list(h.oanalysis.GetSweeps(name)) for name in names},
            "nativeTrees":{name:tree(h.odesign.GetChildObject(name),3) for name in h.odesign.GetChildNames() if name in ("Analysis","Excitations","Radiation","Mesh")},
            "savePerformed":True,"saveScope":"Separate native-saved.aedt checkpoint; immutable exported input preserved.",
            "nativeSavedAnalysis":load_keyword_in_aedt_file(str(checkpoint),"AnalysisSetup"),
            "nativeSavedBoundaries":load_keyword_in_aedt_file(str(checkpoint),"BoundarySetup")}


def convergence(setup, fresh_errors: list) -> dict:
    profiles=setup.get_profile()
    require(hasattr(profiles,"keys") and profiles, "Native convergence profile unavailable")
    candidates=[profiles[key] for key in profiles.keys() if SETUP.casefold() in str(key).casefold()]
    require(len(candidates)==1, "Requested setup profile is absent or ambiguous")
    profile=candidates[0]
    status=" ".join(str(profile.status or "").split()).casefold()
    passes=int(profile.num_adaptive_passes)
    def steps(step):
        yield step
        children=getattr(step,"steps",None)
        if hasattr(children,"values"):
            for child in children.values(): yield from steps(child)
    values=[float(step.delta_s_max) for step in steps(profile.adaptive_pass) if hasattr(step,"delta_s_max")]
    require(all(math.isfinite(value) and value>=0 for value in values), "Invalid adaptive delta S")
    reasons=[]
    if status != "normal completion": reasons.append("unsuccessful terminal status")
    policy=POLICY["adaptive"]
    if not policy["MinimumPasses"] <= passes <= policy["MaximumPasses"]: reasons.append("adaptive pass count outside policy")
    if len(values) != passes-1: reasons.append("adaptive delta S history does not match passes")
    streak=0
    for value in reversed(values):
        if value>policy["MaxDeltaS"]: break
        streak+=1
    if streak<policy["MinimumConvergedPasses"]: reasons.append("two consecutive converged passes absent")
    if fresh_errors: reasons.append("fresh native error messages")
    return {"accepted":not reasons,"status":status,"adaptivePasses":passes,"deltaSValues":values,
            "consecutiveConvergedPasses":streak,"freshErrors":fresh_errors,"reasons":reasons}


def expression_data(data, expression: str) -> tuple[list[float],list[list[float]]]:
    """PyAEDT 1.0.1 expression API; explicitly convert frequency units for dimensionless S."""
    unit=data.units_sweeps["Freq"]
    scales={"Hz":1,"kHz":1e3,"MHz":1e6,"GHz":1e9}
    require(unit in scales, "Unknown native frequency unit")
    x,real=data.get_expression_data(expression,formula="real",convert_to_SI=False,use_quantity=False,sweeps="Freq")
    other_x,imag=data.get_expression_data(expression,formula="imag",convert_to_SI=False,use_quantity=False,sweeps="Freq")
    x=list(x); other_x=list(other_x); real=list(real); imag=list(imag)
    require(x == other_x and len(x)==len(real)==len(imag), "Native complex expression grid differs")
    return [float(value)*scales[unit] for value in x], [[float(a),float(b)] for a,b in zip(real,imag)]


def extract_s11(h, expected_grid: list[float], accepted: bool) -> dict:
    # The native excitation is Feed:1, while the modal report expression is Feed.
    expressions=["S(Feed,Feed)","Z(Feed,Feed)"]
    data=h.post.get_solution_data(expressions=expressions,setup_sweep_name=SETUP+" : "+SWEEP,
                                  domain="Sweep",variations={"Freq":["All"]},primary_sweep_variable="Freq")
    require(data and all(expression in data.expressions for expression in expressions), "Native S/Z report unavailable")
    require(data.units_data[expressions[1]] in ("ohm","Ohm"), "Native impedance expression is not in ohms")
    grid,s=expression_data(data,expressions[0]); z_grid,z=expression_data(data,expressions[1])
    require(grid==z_grid and len(grid)==len(expected_grid) and all(abs(a-b)<=POLICY["frequencyToleranceHz"] for a,b in zip(grid,expected_grid)), "Native discrete sweep differs from requested samples")
    return {"schema":"metaclaw.hfss-complex-s11/1","frequencyHz":grid,"s11Complex":s,"impedanceOhm":z,
            "referenceOhm":50,"referencePlane":"feed","expressions":expressions,
            "convergenceAccepted":accepted,"source":"native HFSS solution data; no interpolation or conjugation"}


def verify_manual_profile(text: str) -> dict:
    """Require native profile evidence for the configured conservative resource cap."""
    require(re.findall(r"(?m)^\s*Design:\s*(\S+)\s*$",text)==["PNGF_Candidate"], "Native profile design binding differs")
    require(re.findall(r"(?m)^\s*Solution setup:\s*(\S+)\s*$",text)==[SETUP], "Native profile setup binding differs")
    require(re.findall(r"(?m)^\s*HPC\s+Type:\s*(\w+)",text)==["Manual"], "Native profile does not establish manual HPC settings")
    matrix=[int(value) for value in re.findall(r"(?m)^\s*Matrix Solve\s{2,}.*\bCores:\s*(\d+),",text)]
    summaries=[(int(a),int(b)) for a,b in re.findall(r"Max number of processes/frequency:\s*(\d+),\s*Total number of cores:\s*(\d+)",text)]
    require(matrix and all(value==4 for value in matrix), "Native profile does not establish four-core matrix solves")
    require(summaries and all(value==(1,4) for value in summaries), "Native profile does not establish one task/four cores")
    require(not re.search(r"\bGPUs?\s*[:=]\s*[1-9]",text,re.I), "Unexpected GPU use in HFSS profile")
    return {"accepted":True,"matrixSolveCount":len(matrix),"resourceSummaryCount":len(summaries),"cores":4,"tasks":1,
            "gpuUseClaimed":False}


def verify_manual_acf(text: str) -> dict:
    """Admit exact manual resources, including PyAEDT's native Boolean spelling."""
    values={}
    for key,expected in (("NumCores","4"),("NumEngines","1"),("NumGPUs","0"),("UseAutoSettings","false")):
        observed=re.findall(r"(?m)^\s*"+key+r"\s*=\s*(\w+)\s*$",text)
        normalized=[item.casefold() for item in observed] if key=="UseAutoSettings" else observed
        require(normalized==[expected], "Manual HPC setting mismatch: "+key)
        values[key]=observed[0]
    return {"accepted":True,"observed":values,"cores":4,"tasks":1,"gpus":0,"automatic":False}
