"""Isolated owned-worker entrypoint for the existing native PNGF preparation."""
from pathlib import Path
import json
import time
import os
import math
from metaclaw_core import yaml_io
from metaclaw_solvers.pngf_reference.rfic_contract import create_contract
from metaclaw_solvers.pngf_reference import preparation_pipeline as native


def worker_deadlines(operation_seconds=1200, prelaunch_seconds=0.):
    """Nest native work, owned watchdog and transport inside one allocation."""
    if (type(operation_seconds) is not int or not 120 <= operation_seconds <= 1200
            or type(prelaunch_seconds) not in (int,float) or not math.isfinite(prelaunch_seconds)
            or prelaunch_seconds < 0):
        raise ValueError('Finite admitted native operation deadline required')
    remaining=operation_seconds-prelaunch_seconds
    if remaining<=100:
        raise ValueError('Insufficient native time after staging and cleanup reserves')
    return dict(native_seconds=remaining-100.,watchdog_seconds=remaining-50.,
                transport_seconds=remaining-20.,build_seconds=min(300.,remaining-100.))


def main():
    started=time.monotonic()
    # Retain the native library's cause before a generic status propagates.
    # Only errors are enabled by default; no global logger/process is modified.
    os.environ['CUDSS_LOG_LEVEL']='1'
    root=Path.cwd();request=yaml_io.read_yaml(root/'request.yaml',max_bytes=32*2**20)
    limits=worker_deadlines(request.get('operation_timeout_seconds',1200),request.get('prelaunch_elapsed_seconds',0.))
    profile=request['execution_profile']
    retained=Path(profile['retained_toolchain'])
    fixture=json.loads((retained/'contract.json').read_text())
    toolchain=json.loads((retained/'toolchain.json').read_text())
    contract=create_contract(request['scene'],fixture,request.get('projections'))
    yaml_io.write_yaml(root/'contract.yaml',contract,overwrite=False,max_bytes=32*2**20)
    native.build(retained/'template',contract,toolchain,root/'build',timeout_seconds=limits['build_seconds'])
    # Build and solve share the admitted operation's native work remainder.
    native_timeout=limits['native_seconds']-(time.monotonic()-started)
    if native_timeout<=0:raise TimeoutError('Native build exhausted the admitted work deadline')
    result=native.run(root/'build',root/'matrices',request['frequencies_Hz'],timeout_seconds=native_timeout,
        mode='serial',geometry_mode='cold',threads=1,assembly_threads=1,device=profile['device'],
        device_budget_gib=profile['device_budget_gib'],host_budget_gib=profile['host_budget_gib'],
        memory_mode=profile['memory_mode'],
        use_cuda_register_memory=profile.get('use_cuda_register_memory',True),
        untracked_device_headroom_bytes=2**30 if profile['memory_mode']=='hybrid' else 0,
        small_failure_state=request.get('small_failure_state',False),
        export_input=bool(request.get('retain_state_budget_bytes',0)),
        retain_state_budget_bytes=request.get('retain_state_budget_bytes',0),
        coherent_source_count=contract.get('factor_source_count',contract['design_dofs']) if request.get('recover_coherent') else 0)
    yaml_io.write_yaml(root/'native-result.yaml',result,overwrite=False,max_bytes=32*2**20)
    if not result['solver_completed']:raise RuntimeError('Native PNGF bank failed; process/stage evidence retained')


if __name__=='__main__':main()
