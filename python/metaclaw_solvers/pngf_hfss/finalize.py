"""Join fresh PNGF execution with the owned HFSS run on the unchanged candidate."""
from __future__ import annotations

import argparse
from pathlib import Path
from metaclaw_core import yaml_io

from .compare import compare, write_artifacts
from .contract import POLICY, require, validate_input
from . import records
from .supervisor import read_latest_snapshot


def validate_fresh_trace(trace: dict, verification: dict, source: dict) -> None:
    require(trace.get("source")==source, "Fresh PNGF trace belongs to a different candidate/revision")
    execution=trace.get("execution",{})
    require(all(execution.get(key) is True for key in ("fresh","native","cpuParityPassed")), "Fresh native PNGF execution and CPU parity are required")
    require(verification.get("sourceJobId")==source["jobId"] and verification.get("candidateId")==source["candidateId"] and verification.get("sourceRevision")==source["revision"], "Fresh PNGF verification source differs")
    require(verification.get("passed") is True, "Fresh PNGF verification did not pass")


def read_pngf_pair(trace_path, verification_path):
    trace_path,verification_path=Path(trace_path),Path(verification_path)
    require(trace_path.suffix==verification_path.suffix and trace_path.suffix in ('.yaml','.json'),
            'PNGF trace and verification require matching declared file formats')
    trace=yaml_io.read_yaml(trace_path,max_bytes=4*1024**2)
    verification=yaml_io.read_yaml(verification_path,max_bytes=4*1024**2)
    require(isinstance(trace,dict) and isinstance(verification,dict),'PNGF evidence records require objects')
    if trace_path.suffix=='.yaml':
        require(trace.get('schema')=='metaclaw.pngf-fixed-trace/2','YAML PNGF trace version mismatch')
        require(verification.get('schema')=='metaclaw.pngf-fixed-candidate-verification/2','YAML PNGF verification version mismatch')
    else:
        require('schema' not in trace and verification.get('schema')=='metaclaw.pngf-fixed-candidate-verification/1',
                'Retained PNGF trace version mismatch')
    return trace,verification


def finalize(hfss_root: Path, pngf_trace_path: Path, verification_path: Path, output: Path, *, original_records: bool=False) -> dict:
    (model,candidate,job),original=records.input_bundle(hfss_root,original=original_records)
    contract=validate_input(model,candidate,job)
    run_path=hfss_root/('run.json' if original else 'run.yaml')
    supervisor_path=hfss_root.with_name(hfss_root.name+'-supervisor')/('supervisor.json' if original else 'supervisor.yaml')
    native=read_latest_snapshot(run_path,original=original)
    supervision=read_latest_snapshot(supervisor_path,original=original)
    require(native.get('schema')=='metaclaw.pngf-hfss-native-run/'+('1' if original else '2'), 'Native run generation mismatch')
    require(supervision.get('schema')=='metaclaw.pngf-hfss-supervisor/'+('1' if original else '2'), 'Supervisor generation mismatch')
    require(supervision.get("timedOut") is False and type(supervision.get("workerExitCode")) is int and supervision["workerExitCode"] in (0,1) and supervision.get("completedAt"), "Native external supervisor did not finish normally")
    require(Path(supervision["runRoot"]).resolve()==hfss_root.resolve(), "Supervisor belongs to a different run")
    hfss=records.read(hfss_root/("hfss-s11.json" if original else "hfss-s11.yaml"),"hfss-s11",original=original)
    pngf,verification=read_pngf_pair(pngf_trace_path,verification_path)
    require(pngf_trace_path.suffix=='.yaml' or original_records,
            'Original PNGF pair requires explicit historical comparison')
    historical=original or pngf_trace_path.suffix=='.json'
    validate_fresh_trace(pngf,verification,model["source"])
    require(native["source"]==hfss["source"]==model["source"], "HFSS result belongs to a different source")
    require(native["policy"]==POLICY and native.get("solveReturned") is True, "Native HFSS solve/policy not established")
    require(native.get("ownedDesktopExited") is True and native.get("sourceBytesUnchanged") is True, "Native lifecycle/input-preservation gate incomplete")
    require(pngf["frequencyHz"]==contract["frequenciesHz"], "Fresh PNGF selected samples differ")
    # Native failure cannot be hidden by a trace-local convergence flag.
    hfss["convergenceAccepted"]=supervision.get("passed") is True and native.get("passed") is True and native.get("convergence",{}).get("accepted") is True
    report=compare(pngf,hfss)
    report.update(source=model["source"],comparisonStage="historical same-candidate comparison" if historical else "fresh PNGF and native HFSS same-candidate comparison",
                  freshPngfExecution=not historical,hfssNativeRunAccepted=native["passed"],
                  historicalEvidenceOnly=historical, newExecutionAuthorized=False,
                  recordPurpose='original evidence comparison' if historical else 'current execution comparison',
                  supervisorAccepted=supervision.get("passed") is True,
                  hfssConvergence=native.get("convergence"),provenance={"hfssRun":str(run_path.resolve()),
                  "pngfTrace":str(pngf_trace_path.resolve()),"pngfVerification":str(verification_path.resolve())})
    require(not output.exists(), "Final comparison output must be fresh")
    write_artifacts(report,output)
    return report


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("hfss-root","pngf-trace","verification","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--original-records",action="store_true",help="Explicit historical comparison only; never authorizes a new run")
    args=parser.parse_args()
    report=finalize(args.hfss_root,args.pngf_trace,args.verification,args.output,original_records=args.original_records)
    print(yaml_io.dumps({"comparison":str(args.output/"comparison.yaml"),"engineeringAgreementAccepted":report["engineeringAgreementAccepted"],"scientificValidation":False}))
    return 0 if report["engineeringAgreementAccepted"] else 1


if __name__=="__main__":
    raise SystemExit(main())
