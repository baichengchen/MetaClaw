"""Headless physical60 study within the existing RFIC inverse CLI ownership.

Resolution/export are implemented without initializing or resetting a campaign
ledger. Native synthesis is refused until its actual prerequisites are present.
"""
from __future__ import annotations

from datetime import datetime, timezone
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import uuid

from metaclaw_core import yaml_io
from .contract60 import STUDY_ID, frozen_specification, validate_scene, validate_specification
from .design60 import compile_candidate60, export_gds60
from .physical_checks60 import NOT_RUN, copy_physical_checks, load_physical_checks
from .completion60 import assess_completion

ROOT = Path(__file__).resolve().parents[3]
SPECIFICATION = ROOT / "docs/rfic-studio/physical60/specification.yaml"


def readiness(scene, specification, *, physical_checks=None):
    validate_scene(scene)
    validate_specification(specification)
    proof=load_physical_checks(scene,physical_checks) if physical_checks is not None else None
    assessment=deepcopy(scene)
    if proof is not None:
        assessment["qualification"]["blockers"]=[b for b in assessment["qualification"]["blockers"] if b!=NOT_RUN]
    blockers = list(assessment["qualification"]["blockers"])
    try:
        validate_scene(assessment, require_native=True)
    except ValueError as exc:
        blockers.append(str(exc))
    for name in ("stability", "field_comparison"):
        if specification[name]["status"] != "admitted":
            blockers.append(name + " has not been frozen and admitted for this solver/model combination")
    blockers.extend([
        "Measured full-network PNGF preparation and numerical qualification receipt absent",
        "Native physical60 coupled evaluator and DC admission not yet connected to search",
        "Independent HFSS native convergence/field verification absent",
        "Physical search allocation not admitted from measured throughput",
    ])
    # Imported completion flags are not evidence. Native stage adapters must
    # supply freshly verified outcomes once they are connected to this path.
    completion=assess_completion(dict(study_id=STUDY_ID,candidate_id=scene['candidate_id'],
        candidate=scene,specification=specification),specification)
    return dict(schema="metahz.rfic-physical60-readiness/1", study_id=STUDY_ID,
                candidate_id=scene["candidate_id"], ready=False, blockers=list(dict.fromkeys(blockers)),
                display_ready=True, source_results_inherited=False, solver_launched=False,
                old_campaign_ledger_modified=False,physical_checks=proof,completion=completion)


def _json_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def resolve(root, *, parameters=None, physical_checks=None, candidate=None):
    root = Path(root).absolute()
    if root.exists():
        raise FileExistsError("Physical study output already exists; use doctor to inspect it or choose a new directory")
    if importlib.util.find_spec("gdstk") is None:
        raise ModuleNotFoundError("GDS export requires the explicitly configured gdstk geometry dependency; no partial study was written")
    if candidate is not None and parameters is not None:
        raise ValueError('A retained candidate and new compiler parameters are mutually exclusive')
    # Preserve the actual S1 proposal/parent and polygon arrays. Recompiling
    # parameters here would silently replace its identity and causal lineage.
    scene = deepcopy(candidate) if candidate is not None else compile_candidate60(parameters)
    validate_scene(scene)
    spec = yaml_io.read_yaml(SPECIFICATION) if SPECIFICATION.exists() else frozen_specification(
        created_at=datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
    # A deterministic engineering envelope is frozen, while physical legality
    # remains an independent DRC/LVS gate. This is not RF-target modification.
    spec["footprint"] = dict(status="frozen_design_envelope",
                             envelope_um=scene["cell_envelope_um"],
                             physical_checks_scope="Each candidate requires its own DRC/LVS evidence; no family-wide qualification")
    outputs = {"candidate.json": scene, "specification.json": spec,
               "technology_manifest.json": scene["technology"], "device_partition.json": scene["partition"],
               "port_manifest.json": scene["ports"], "intended_connectivity.json": scene["netlist"],
               "readiness.json": readiness(scene, spec,physical_checks=physical_checks)}
    outputs['completion.json']=outputs['readiness.json']['completion']
    if physical_checks is not None:
        outputs["physical-check-import.json"]=outputs["readiness.json"]["physical_checks"]
    # Build in a private sibling directory and publish only after every output
    # is complete. A failed staging directory is retained for diagnosis; it is
    # never presented as the user's completed study.
    root.parent.mkdir(parents=True, exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix=".rfic60-export-",dir=root.parent))
    for name, value in outputs.items():
        _json_new(staging/name, value)
    export_gds60(scene, staging/"layout.gds")
    if physical_checks is not None:
        copy_physical_checks(physical_checks,staging/"physical-checks")
    (staging/"README.md").write_text(
        "# Physical 60 GHz development candidate\n\n"
        "This bundle contains the actual canonical polygons, GDS, technology/device/port "
        "ownership, intended connectivity, fixed targets and explicit unresolved gates. "
        "It contains no solved amplifier result or fields. See readiness.json.\n\n"
        "Created by metaclaw_solvers.rfic_inverse resolve --study " + STUDY_ID + ". "
        "Reproduction requires this repository's matching source revision, configured "
        "CPython 3.11.7, gdstk and the declared PDK assets. Native dependencies and "
        "physical qualification are not bundled or implied. No installed/public preset "
        "is promoted by this export.\n", encoding="utf-8")
    if root.exists():
        raise FileExistsError("Output appeared during export; complete staged study retained at "+str(staging))
    os.rename(staging,root)
    return outputs["readiness.json"]


def doctor(root, *, physical_checks=None):
    """Inspect the recorded candidate without recompiling or rewriting proof."""
    root=Path(root)
    scene=json.loads((root/"candidate.json").read_text(encoding="utf-8"))
    specification=json.loads((root/"specification.json").read_text(encoding="utf-8"))
    if specification.get("study_id")!=STUDY_ID:
        raise ValueError("Saved specification belongs to another physical study")
    if physical_checks is None and (root/"physical-checks").exists():physical_checks=root/"physical-checks"
    receipt=readiness(scene,specification,physical_checks=physical_checks)
    if not (root/"layout.gds").is_file():
        receipt["blockers"].append("Recorded study GDS is absent; geometry export is incomplete")
    if (root/'execution').exists():
        from .execution60 import PhysicalStudyExecution
        execution=PhysicalStudyExecution(root)
        receipt['recorded_native_stages']=execution.stage_history()
        receipt['recorded_stages_are_reusable_proof']=False
        receipt['execution_usage']=execution.ledger.snapshot()
    return receipt


def main_command(args):
    if args.command not in {"resolve", "doctor", "status", "export", "verify", "evaluate", "optimize", "resume"}:
        raise ValueError("Physical60 supports resolve, doctor, status, retained native stage replay, readiness-gated search and export now; native qualification "
                         "require the unresolved physical60 readiness gates, not the old 50 GHz evaluator")
    allocation_path=getattr(args,'allocation',None)
    if allocation_path is not None and args.command not in {'verify','evaluate','optimize','resume'}:
        raise ValueError('A stage allocation belongs to verify, evaluate, optimize or resume')
    if args.command in {'optimize','resume'}:
        from .execution60 import PhysicalStudyExecution
        if (args.candidate or args.parameters or getattr(args,'reconcile',None) or
                any(getattr(args,name,None) is not None for name in ('evidence','replay_seconds','memory_mib','physical_checks'))):
            raise ValueError('Physical search readiness uses the original saved inputs and ledger; edits or external retry receipts are not admitted')
        allocation=yaml_io.read_yaml(allocation_path) if allocation_path else None
        result=PhysicalStudyExecution(args.out,allocation=allocation).record_search_readiness()
        print(json.dumps(result,indent=2))
        return 2
    if args.command in {'verify','evaluate'}:
        from .replay60 import run_owned_reader
        import psutil
        if (getattr(args,'evidence',None) is None or getattr(args,'replay_seconds',None) is None or
                getattr(args,'memory_mib',None) is None or args.candidate or args.parameters):
            raise ValueError('Verify requires saved study, evidence, replay-seconds and memory-mib; no candidate edits')
        if not 256 <= args.memory_mib <= 8192:
            raise ValueError('Explicit retained replay allocation from256to8192MiB required')
        receipt=doctor(args.out,physical_checks=getattr(args,'physical_checks',None))
        scene=json.loads((Path(args.out)/'candidate.json').read_text(encoding='utf-8'))
        owner=psutil.Process()
        def memory_check():
            if owner.memory_info().rss > args.memory_mib*2**20:
                raise MemoryError('Retained evidence process memory ceiling')
        if args.command=='evaluate' or allocation_path is not None or (Path(args.out)/'execution').exists():
            from .execution60 import PhysicalStudyExecution
            allocation=yaml_io.read_yaml(allocation_path) if allocation_path else None
            result=PhysicalStudyExecution(args.out,allocation=allocation).replay_native(args.evidence,
                memory_budget_bytes=args.memory_mib*2**20,timeout_seconds=args.replay_seconds,checkpoint=memory_check)
        else:
            destination=Path(args.out)/('native-evidence-replay-'+uuid.uuid4().hex)
            result=run_owned_reader(args.evidence,expected_scene=scene,memory_budget_bytes=args.memory_mib*2**20,
                timeout_seconds=args.replay_seconds,output=destination,checkpoint=memory_check)
            result['output']=str(destination)
        # Keep the raw numerical result distinct from the unqualified overall
        # study. Each explicit replay has an immutable new receipt.
        print(json.dumps(dict(study_id=STUDY_ID,output=result['output'],conditional_native_evidence_verified=True,
            ready=False,completion=receipt['completion'],verification=result['verification'],stage=result.get('stage')),indent=2))
        return 2
    if any(getattr(args,name,None) is not None for name in ('evidence','replay_seconds','memory_mib')):
        raise ValueError('Evidence replay options require physical60 verify')
    if args.command in {"doctor","status"}:
        if args.parameters or args.candidate:
            raise ValueError("Doctor inspects the saved candidate; it does not apply candidate or parameter edits")
        receipt=doctor(args.out,physical_checks=getattr(args,"physical_checks",None))
    else:
        parameters = yaml_io.read_yaml(args.parameters) if args.parameters else None
        candidate = yaml_io.read_yaml(args.candidate,max_bytes=16*1024*1024) if args.candidate else None
        receipt = resolve(args.out, parameters=parameters,physical_checks=getattr(args,"physical_checks",None),candidate=candidate)
    print(json.dumps(dict(study_id=STUDY_ID, output=str(args.out), ready=receipt["ready"],
                          blocker_count=len(receipt["blockers"]), solver_launched=False,
                          blockers=receipt['blockers'],completion=receipt['completion'],
                          recorded_native_stages=receipt.get('recorded_native_stages',[]),
                          recorded_stages_are_reusable_proof=False,
                          execution_usage=receipt.get('execution_usage')), indent=2))
    return 2 if args.command in {"doctor","status"} and not receipt["ready"] else 0
