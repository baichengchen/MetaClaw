"""External wall-clock watchdog for an explicit owned PyAEDT worker process.

The supervisor remains responsive while PyAEDT blocks inside native analysis.
It never enumerates unrelated processes for termination: only observed worker
descendants or the run's PID/creation/executable/port-bound Desktop are eligible.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time
import re
import queue
import threading

from .contract import require, validate_input
from . import records
from .native import AEDT

MAX_WALL_SECONDS = 7200


def _stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def process_identity(process) -> dict:
    return {"pid":process.pid,"creationTime":process.create_time(),"executable":process.exe()}


def identity_matches(process, identity: dict) -> bool:
    try:
        return process.pid == identity["pid"] and process.create_time() == identity["creationTime"] and Path(process.exe()).resolve() == Path(identity["executable"]).resolve()
    except (OSError, KeyError):
        return False


def requested_port_matches(command: list[str], port: int) -> bool:
    if type(port) is not int or not 1<=port<=65535:
        return False
    return bool(re.search(r"(?:^|\s)-grpcsrv(?:\s+|=|:)"+str(port)+r"(?:\s|$)"," ".join(command),re.I))


def read_latest_snapshot(path: Path, *, original: bool=False) -> dict:
    return records.snapshot(path, path.stem, original=original)


def _read_run(root: Path) -> dict:
    return read_latest_snapshot(root/'run.yaml')


def _save(path: Path, record: dict) -> None:
    records.save_snapshot(path, record, path.stem)


def _owned_snapshot(worker, known: dict, run: dict) -> list[dict]:
    import psutil
    roots=[]
    try:
        if identity_matches(worker,known[worker.pid]): roots.append(worker)
    except psutil.Error:
        pass
    desktop=run.get("ownedDesktop"); desktop_verified=False
    if desktop and desktop.get("verified") is True:
        try:
            process=psutil.Process(desktop["pid"])
            require(Path(desktop["executable"]).resolve()==AEDT.resolve(), "Unexpected recorded Desktop executable")
            if identity_matches(process,desktop):
                known[process.pid]={**process_identity(process),"ownership":"verified run PID, creation time and configured executable"}
                roots.append(process)
                desktop_verified=True
        except (psutil.Error,ValueError):
            pass
    # Constructor hangs can occur before PyAEDT returns a usable Desktop. The
    # persisted unique requested port and launch-time/executable identity allow
    # recovery of only the matching newly created native process.
    launch_time=run.get("desktopLaunchStartedAtEpochSeconds")
    port=run.get("requestedGrpcPort")
    excluded={item["pid"] for item in run.get("preExistingDesktopIdentities",[])}
    if not desktop_verified and isinstance(launch_time,(int,float)) and type(port) is int:
        for process in psutil.process_iter(["pid","name"]):
            try:
                info=process.info
                # Windows command-line reads can be very slow. Apply cheap name
                # and exclusion filters before querying creation/executable,
                # and inspect command lines only for eligible new Desktops.
                if info["pid"] in excluded or not info["name"] or info["name"].casefold()!="ansysedt.exe":
                    continue
                if process.create_time()<launch_time-2 or Path(process.exe()).resolve()!=AEDT.resolve():
                    continue
                if requested_port_matches(process.cmdline(),port):
                    known[process.pid]={**process_identity(process),"ownership":"new configured Desktop bound to persisted requested gRPC port"}
                    roots.append(process)
            except psutil.Error:
                pass
    # Observed ancestry is evidence of ownership even if a child is later
    # reparented. PID reuse is checked again immediately before every action.
    for root in roots:
        try:
            for child in root.children(recursive=True):
                known[child.pid]={**process_identity(child),"ownership":"observed descendant of owned process","ancestorPid":root.pid}
        except psutil.Error:
            pass
    result=[]
    for identity in known.values():
        try:
            process=psutil.Process(identity["pid"])
            if identity_matches(process,identity):
                cpu=process.cpu_times()
                result.append({**identity,"cpuSeconds":cpu.user+cpu.system,"residentBytes":process.memory_info().rss,"status":process.status()})
        except psutil.Error:
            pass
    return result


def cleanup_owned(known: dict) -> list[dict]:
    """Terminate then kill only proven still-identical processes after a timeout."""
    import psutil
    actions=[]; waiting=[]
    # Terminate leaf workers before the parent so no new solve is submitted.
    for identity in reversed(list(known.values())):
        try:
            process=psutil.Process(identity["pid"])
            if not identity_matches(process,identity):
                actions.append({"pid":identity["pid"],"action":"refused_identity_changed"}); continue
            process.terminate(); waiting.append((process,identity))
            actions.append({"pid":process.pid,"action":"terminate_owned"})
        except psutil.NoSuchProcess:
            pass
        except psutil.Error as error:
            actions.append({"pid":identity["pid"],"action":"termination_error","error":str(error)})
    _,alive=psutil.wait_procs([process for process,_ in waiting],timeout=10)
    for process in alive:
        identity=next(value for candidate,value in waiting if candidate.pid==process.pid)
        try:
            if identity_matches(process,identity):
                process.kill(); actions.append({"pid":process.pid,"action":"kill_owned_after_grace"})
        except psutil.Error as error:
            actions.append({"pid":process.pid,"action":"kill_error","error":str(error)})
    psutil.wait_procs(alive,timeout=5)
    for process,identity in waiting:
        try: remains=identity_matches(process,identity) and process.is_running()
        except psutil.Error: remains=False
        actions.append({"pid":process.pid,"action":"exit_observation","exited":not remains})
    return actions


def forced_native_cleanup(known: dict, actions: list[dict]) -> bool:
    native_names={"ansysedt.exe","hfsscomengine.exe"}
    return any(item["action"] in ("terminate_owned","kill_owned_after_grace") and Path(known[item["pid"]]["executable"]).name.casefold() in native_names for item in actions)


class _Telemetry:
    """Read-only process inventory never blocks the wall-clock control loop."""
    def __init__(self):
        self.results=queue.Queue()
        self.pending=False
        self.latest=[]
        self.error=None
        self.sampled_at=None
        self.sample_seconds=None

    def poll(self, worker, known: dict, native: dict) -> list[dict]:
        try:
            updated,rows,error,sampled_at,sample_seconds=self.results.get_nowait()
            known.update(updated); self.latest=rows; self.error=error; self.pending=False
            self.sampled_at=sampled_at; self.sample_seconds=sample_seconds
        except queue.Empty:
            pass
        if not self.pending:
            self.pending=True
            local_known=dict(known)
            def collect():
                started=time.monotonic()
                try:
                    rows=_owned_snapshot(worker,local_known,native)
                    self.results.put((local_known,rows,None,_stamp(),time.monotonic()-started))
                except Exception as error:
                    self.results.put((local_known,[],str(error),_stamp(),time.monotonic()-started))
            threading.Thread(target=collect,name="hfss-owned-process-inventory",daemon=True).start()
        return self.latest


def run_supervised(project: Path, model: Path, candidate: Path, job: Path, root: Path, *, execute: bool=False, wall_seconds: int=MAX_WALL_SECONDS) -> dict:
    require(execute is True, "Native supervisor requires explicit execution authorization")
    require(type(wall_seconds) is int and 60<=wall_seconds<=MAX_WALL_SECONDS, "Supervisor limit must be 60–7200 seconds")
    validate_input(*(records.read_input(path,role) for path,role in zip((model,candidate,job),records.INPUT_ROLES)))
    root=root.resolve(); control=root.with_name(root.name+"-supervisor")
    require(not root.exists() and not control.exists(), "Native and supervisor roots must be fresh")
    control.mkdir(parents=True)
    command=[sys.executable,"-B","-m","metaclaw_solvers.pngf_hfss.runner","_worker","--execute"]
    for name,value in (("project",project),("model",model),("candidate",candidate),("job",job),("run-root",root)):
        command += ["--"+name,str(value.resolve())]
    report={"schema":"metaclaw.pngf-hfss-supervisor/2","startedAt":_stamp(),"maxWallSeconds":wall_seconds,
            "runRoot":str(root),"passed":False,"timedOut":False,"cleanup":[],"snapshotIntervalSeconds":10}
    started=time.monotonic(); known={}; last_native={}; telemetry=_Telemetry()
    import psutil
    with (control/"worker.log").open("w",encoding="utf8") as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        worker=psutil.Process(process.pid)
        known[worker.pid]={**process_identity(worker),"ownership":"supervisor-created worker"}
        report["worker"]=known[worker.pid]
        try:
            while True:
                current=_read_run(root)
                if current: last_native=current
                native=last_native
                # A completed ownership checkpoint can be used for cleanup
                # even while read-only telemetry is slow. Every cleanup action
                # revalidates this identity against the actual OS process.
                desktop=native.get("ownedDesktop")
                if desktop and desktop.get("verified") is True and Path(desktop["executable"]).resolve()==AEDT.resolve():
                    known[desktop["pid"]]=desktop
                rows=telemetry.poll(worker,known,native)
                elapsed=time.monotonic()-started
                snapshot={"at":_stamp(),"elapsedSeconds":elapsed,"nativeStage":native.get("stage"),
                          "processes":rows,"telemetryPending":telemetry.pending,"telemetryError":telemetry.error,
                          "processSampleAt":telemetry.sampled_at,"processSampleSeconds":telemetry.sample_seconds}
                report["latest"]=snapshot
                records.append_progress(control,snapshot)
                _save(control/"supervisor.yaml",report)
                code=process.poll()
                if code is not None:
                    report["workerExitCode"]=code
                    report["passed"]=code==0 and native.get("passed") is True
                    # A failed worker may have left its owned native process
                    # alive. Clean those descendants without touching others.
                    if known:
                        report["cleanup"]=cleanup_owned(known)
                        if forced_native_cleanup(known,report["cleanup"]):
                            report["passed"]=False
                            report["cleanupReason"]="Worker exited leaving owned native descendants"
                    break
                if time.monotonic()-started>=wall_seconds:
                    report["timedOut"]=True
                    report["cleanup"]=cleanup_owned(known)
                    process.wait(timeout=10)
                    native=_read_run(root) or last_native
                    native.update(passed=False,stage="supervisor_timeout",supervisorTimedOut=True,
                                  supervisorCleanup=report["cleanup"],completedAt=_stamp(),
                                  previousHpcConfigurationRestoreConfirmed=False)
                    native.setdefault("errors",[]).append("External supervisor reached the predeclared wall-clock limit")
                    root.mkdir(exist_ok=True)
                    _save(root/"run.yaml",native)
                    break
                time.sleep(min(10,max(.1,wall_seconds-(time.monotonic()-started))))
        except BaseException:
            report["interrupted"]=True; report["cleanup"]=cleanup_owned(known)
            raise
        finally:
            report["completedAt"]=_stamp(); _save(control/"supervisor.yaml",report)
    return report
