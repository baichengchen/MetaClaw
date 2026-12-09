"""Private owned-process entrypoint; never accepts paths through public HTTP."""
from __future__ import annotations

import argparse
from . import workspace_records
from pathlib import Path
import traceback
from .workspace_service import atomic_yaml


class Cancellation:
    def __init__(self,path): self.path=path
    def is_set(self): return self.path.exists()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',required=True)
    args=parser.parse_args(argv)
    path=Path(args.request).resolve(strict=True)
    request=workspace_records.read(path)
    output=path.parent
    try:
        if request['solver']=='pngf':
            from .pngf_gpu.workspace_evaluator import Evaluator
        elif request['solver']=='witwin_maxwell':
            from .witwin_fdtd.workspace_evaluator import Evaluator
        else:
            raise ValueError('Unknown solver worker')
        evaluator=Evaluator(request['configuration'])
        result=evaluator.evaluate(request['scene'],request['candidate'],request['settings'],output,
            lambda value:atomic_yaml(output/'progress.yaml',value),Cancellation(output/'cancel'),
            operation=request['operation'],native_run_id=request['id'])
        atomic_yaml(output/'worker-result.yaml',{'status':'succeeded','result':result})
        return 0
    except Exception as exc:
        traceback.print_exc()
        atomic_yaml(output/'worker-result.yaml',{'status':'failed','error':str(exc)})
        return 1


if __name__=='__main__':
    raise SystemExit(main())
