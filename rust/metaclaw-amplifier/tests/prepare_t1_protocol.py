"""Read-only original T1 protocol oracle. No native/model process or filesystem ledger."""
import itertools
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core import rfic_circuit_t1_contract as c
out=Path(sys.argv[1]);out.parent.mkdir(parents=True,exist_ok=True)
if out.exists():raise ValueError('Retain prior oracle')
v=dict(frozen={},allocation={},storage=c.storage_arithmetic(),program=c.program_arithmetic(),points=[],plan_schema=c.plan_schema('parent',['trial']))
for arm in c.ARMS:
    for timeout in [1,90,120,180,600]:
        key=f'{arm}-{timeout}'
        v['frozen'][key]=c.frozen_protocol(arm,timeout)
        v['allocation'][key]=c.arm_allocation(arm,'campaign','2026-10-13T00:00:00.000Z',native_timeout_seconds=timeout)
for coords in itertools.product([0,40,70],[0,46,80],[0,20,30],[0,10,20]):
    indices=dict(zip(c.CONTROL_NAMES,coords))
    v['points'].append(dict(indices=indices,point=c.point_from_indices(indices),key=c.point_key(indices)))
out.write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(points=len(v['points']),frozen=len(v['frozen']),native_calls=0,model_calls=0)))
