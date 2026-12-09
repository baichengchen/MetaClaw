"""Explicit existing-project HFSS comparison runner; no execution on import.

``preflight`` reads installation state. ``run --execute`` checks out licenses and
starts a fresh owned AEDT process. The caller must authorize this separate stage.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import socket
import time

from .compare import compare, write_artifacts
from . import records
from metaclaw_core import yaml_io
from .contract import POLICY, require, validate_input
from .native import (AEDT, SETUP, capture_readback, check_license, convergence,
                     extract_s11, message_delta, messages, preflight, stamp, verify_manual_profile, verify_manual_acf)
from .readback import verify


def write_record(path: Path, value) -> None:
    records.save_snapshot(path, value, path.stem)


def project_path_gate(project: Path) -> None:
    require(project.is_absolute() and project.suffix.casefold()==".aedt", "Absolute AEDT project path required")
    sentinel=str(project)+r"results\PNGF_Candidate.results\DV16_S15_V99_F99\matrixReordering_1x1_CotreeOff_Full.datx"
    require(len(sentinel)<=240, "Projected native results path exceeds 240 characters; use a short fresh run root")


def run(project_source: Path, model_path: Path, candidate_path: Path, job_path: Path, root: Path, *, execute: bool=False) -> dict:
    require(execute is True, "Native launch/solve requires explicit execute authorization")
    model,candidate,job=(records.read_input(path,role) for path,role in zip((model_path,candidate_path,job_path),records.INPUT_ROLES))
    contract=validate_input(model,candidate,job)
    root=root.resolve(); project=root/"model.aedt"; project_path_gate(project)
    require(project_source.suffix.casefold()==".aedt" and project_source.is_file(), "Native exported AEDT source missing")
    require(not root.exists(), "Run root must be fresh; existing results are never overwritten")
    installation=preflight()
    root.mkdir(parents=True,exist_ok=False)
    original=project_source.read_bytes()
    require(original and b"$begin 'AnsoftProject'" in original, "Expected a plain-text native AEDT export")
    project.write_bytes(original)
    originals=root/'source-inputs'; originals.mkdir()
    for role,path,value in zip(records.INPUT_ROLES,(model_path,candidate_path,job_path),(model,candidate,job)):
        retained=originals/(role+path.suffix)
        shutil.copyfile(path,retained)
        require(records.read_input(retained,role)==value,'Input changed during native preparation')
        records.write(root/(role+'.yaml'),value,role)
    write_record(root/"comparison-contract.yaml",contract)
    write_record(root/"installation-preflight.yaml",installation)
    report={"schema":"metaclaw.pngf-hfss-native-run/2","startedAt":stamp(),"passed":False,
            "source":model["source"],"policy":POLICY,"project":str(project),"errors":[],
            "solveStarted":False,"solveReturned":False,"scientificValidation":False,"artifacts":{}}
    h=None; owned=None; old_config=None; before={}; launch_time=None; grpc_port=None
    def checkpoint(stage):
        report["stage"]=stage; report["updatedAt"]=stamp(); write_record(root/"run.yaml",report)
    try:
        report["licenseCheckouts"]=check_license(); checkpoint("license_gate_passed")
        import psutil
        from ansys.aedt.core import Hfss
        before={p.pid:p.create_time() for p in psutil.process_iter() if p.name().casefold()=="ansysedt.exe"}
        report["preExistingDesktopIdentities"]=[{"pid":pid,"creationTime":created} for pid,created in before.items()]
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1",0)); grpc_port=reserved.getsockname()[1]
        report["requestedGrpcPort"]=grpc_port
        launch_time=time.time()
        report["desktopLaunchStartedAtEpochSeconds"]=launch_time
        checkpoint("launching_desktop")
        h=Hfss(project=str(project),design="PNGF_Candidate",version="2024.2",non_graphical=True,
               new_desktop=True,close_on_exit=True,remove_lock=False,port=grpc_port)
        process=psutil.Process(int(h.desktop_class.aedt_process_id))
        require(process.pid not in before and process.create_time()>=launch_time-2 and Path(process.exe()).resolve()==AEDT.resolve(), "AEDT ownership not established; no cleanup against unowned process")
        version=str(h.odesktop.GetVersion())
        owned={"verified":True,"pid":process.pid,"creationTime":process.create_time(),"executable":process.exe(),
               "version":version,"grpcPort":h.desktop_class.port,"runRoot":str(root)}
        report["ownedDesktop"]=owned; checkpoint("owned_desktop_open")
        require(version.startswith("2024.2") and h.design_name=="PNGF_Candidate" and owned["grpcPort"]==grpc_port, "Wrong native version/design/requested port")
        setup=h.get_setup(SETUP)
        require(setup and setup.name==SETUP, "Native comparison setup missing")
        setup.auto_update=False
        for key,value in POLICY["adaptive"].items(): setup.props[key]=value
        require(setup.update() is True, "Native adaptive-policy update failed")
        readback=capture_readback(h,root,owned,project_source.read_bytes()==original)
        report["activeNativeProject"]=str(root/"native-saved.aedt")
        write_record(root/"native-input-readback.yaml",readback)
        gate=verify(readback,model,POLICY["adaptive"])
        write_record(root/"native-input-verification.yaml",gate)
        require(gate["passed"], "Native input semantic readback failed: "+", ".join(row["name"] for row in gate["checks"] if not row["passed"]))
        old_config=h.odesktop.GetRegistryString("Desktop/ActiveDSOConfigurations/HFSS")
        require(isinstance(old_config,str) and old_config, "Cannot preserve previous HPC configuration")
        report["previousHpcConfiguration"]=old_config
        require(h.set_custom_hpc_options(**POLICY["resources"]) is True, "Manual HPC configuration failed")
        acf=Path(h.working_directory)/"pyaedt_config.acf"
        require(acf.is_file(), "Manual HPC file missing")
        acf_text=acf.read_text(encoding="utf-8-sig")
        shutil.copyfile(acf,root/"manual-hpc.acf")
        report["hpcFileAdmission"]=verify_manual_acf(acf_text)
        require(h.odesktop.GetRegistryString("Desktop/ActiveDSOConfigurations/HFSS")=="pyaedt_config", "Manual HPC configuration is not active")
        report["hpcRequest"]=POLICY["resources"]
        before_errors=messages(h)
        report["solveStarted"]=True; report["solveStartedAt"]=stamp(); checkpoint("solving")
        # Configuration was positively admitted above; avoid analyze_setup's
        # permissive fallback when setting a custom HPC file fails internally.
        started=time.monotonic()
        report["solveReturned"]=h.analyze_setup(SETUP,blocking=True)
        report["solveSeconds"]=time.monotonic()-started
        require(report["solveReturned"] is True, "Native analyze_setup did not return True")
        fresh_errors=message_delta(before_errors,messages(h))
        export_errors=[]
        for name,method in (("native-convergence.conv",h.export_convergence),("native-profile.prof",h.export_profile),("native-mesh.mstat",h.export_mesh_stats)):
            path=root/name
            try:
                returned=method(SETUP,output_file=str(path))
                require(returned and path.is_file() and path.stat().st_size>0, "Missing native export: "+name)
                report["artifacts"][name]=str(path)
            except Exception as error:
                export_errors.append(name+": "+str(error))
        report["nativeExportErrors"]=export_errors
        # Preserve native files before interpreting their format. A parser
        # mismatch must not discard available S11 diagnostics or profile text.
        try:
            report["convergence"]=convergence(setup,fresh_errors)
        except Exception as error:
            report["convergence"]={"accepted":False,"parserError":str(error),"freshErrors":fresh_errors}
        try:
            report["nativeResourceEvidence"]=verify_manual_profile((root/"native-profile.prof").read_text(encoding="utf-8-sig",errors="replace"))
        except Exception as error:
            report["nativeResourceEvidence"]={"accepted":False,"error":str(error)}
        hfss=extract_s11(h,contract["frequenciesHz"],report["convergence"]["accepted"])
        hfss["source"]=model["source"]
        write_record(root/"hfss-s11.yaml",hfss)
        rf=candidate["rf"]
        pngf={"frequencyHz":rf["frequencyHz"],"s11Complex":[row[0][0] for row in rf["sParametersComplex"]],
              "impedanceOhm":[row[0][0] for row in rf["impedanceMatrixOhm"]],"referenceOhm":50,"referencePlane":"feed"}
        write_record(root/"pngf-s11.yaml",pngf)
        comparison=compare(pngf,hfss); comparison["source"]=model["source"]
        comparison["comparisonStage"]="provisional: retained completed PNGF trace; fresh post-integration PNGF comparison pending"
        comparison["freshPngfExecution"]=False
        comparison["hfssConvergence"]=report["convergence"]
        write_artifacts(comparison,root/"comparison")
        report["comparison"]=str(root/"comparison/comparison.yaml")
        report["engineeringAgreementAccepted"]=comparison["engineeringAgreementAccepted"]
        report["passed"]=report["convergence"]["accepted"] and not fresh_errors and not export_errors and report["nativeResourceEvidence"]["accepted"]
        require(h.save_project() is True, "Native final save failed")
        checkpoint("native_complete" if report["passed"] else "native_unconverged")
    except Exception as error:
        report["passed"]=False; report["errors"].append(type(error).__name__+": "+str(error)); checkpoint("failed")
    finally:
        if h is None and launch_time is not None:
            # Inventory only: a constructor can spawn a process before throwing.
            # Never attach to or terminate a process whose ownership is unknown.
            import psutil
            spawned=[]
            for process in psutil.process_iter(["pid","name"]):
                info=process.info
                if info["pid"] not in before and info["name"] and info["name"].casefold()=="ansysedt.exe" and process.create_time()>=launch_time-2:
                    executable=process.exe()
                    if Path(executable).resolve()!=AEDT.resolve():
                        continue
                    command=process.cmdline() or []
                    port_bound=any(str(grpc_port) in item and "grpcsrv" in item.casefold() for item in command)
                    if not port_bound:
                        port_bound=any("grpcsrv" in item.casefold() and index+1<len(command) and command[index+1]==str(grpc_port) for index,item in enumerate(command))
                    spawned.append({"pid":info["pid"],"creationTime":process.create_time(),"executable":executable,
                                    "matchesRequestedPort":port_bound,"cleanupPerformed":False})
            report["launchFailureProcessInventory"]=spawned
            if spawned: report["errors"].append("Launch failed after new Desktop appeared; retained bounded process inventory for owned recovery")
        if h is not None and owned is not None:
            try:
                import psutil
                process=psutil.Process(owned["pid"])
                require(process.create_time()==owned["creationTime"] and Path(process.exe()).resolve()==AEDT.resolve(), "Owned PID identity changed; cleanup refused")
                if old_config:
                    try:
                        require(h.set_hpc_from_file(configuration_name=old_config) is True, "Previous HPC configuration restore failed")
                    except Exception as error:
                        report["passed"]=False; report["errors"].append("HPC restore: "+str(error))
                report["releaseReturned"]=h.release_desktop(close_projects=True,close_desktop=True)
                try: process.wait(timeout=30)
                except psutil.TimeoutExpired: pass
                report["ownedDesktopExited"]=not process.is_running()
                require(report["releaseReturned"] is True and report["ownedDesktopExited"], "Owned Desktop release incomplete")
            except Exception as error:
                report["passed"]=False; report["errors"].append("Owned cleanup: "+str(error))
        report["sourceBytesUnchanged"]=project_source.read_bytes()==original
        if not report["sourceBytesUnchanged"]: report["passed"]=False
        report["completedAt"]=stamp(); write_record(root/"run.yaml",report)
    return report


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    check=sub.add_parser("preflight"); check.add_argument("--output",type=Path,required=True)
    for command in ("run","_worker"):
        native=sub.add_parser(command)
        for name in ("project","model","candidate","job","run-root"):
            native.add_argument("--"+name,type=Path,required=True)
        native.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    if args.command=="preflight":
        require(args.output.suffix==".yaml", "Current preflight output requires .yaml")
        result=preflight(); args.output.parent.mkdir(parents=True,exist_ok=True)
        records.write(args.output,result,'installation-preflight')
        print(yaml_io.dumps({"preflight":True,"launchPerformed":False,"output":str(args.output)})); return 0
    if args.command=="run":
        from .supervisor import run_supervised
        result=run_supervised(args.project,args.model,args.candidate,args.job,args.run_root,execute=args.execute)
        print(yaml_io.dumps({"passed":result["passed"],"supervisor":str(args.run_root.with_name(args.run_root.name+"-supervisor")/"supervisor.yaml"),"timedOut":result["timedOut"]}))
        return 0 if result["passed"] else 1
    result=run(args.project,args.model,args.candidate,args.job,args.run_root,execute=args.execute)
    print(yaml_io.dumps({"passed":result["passed"],"report":str(args.run_root/"run.yaml"),"errors":result["errors"]}))
    return 0 if result["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
