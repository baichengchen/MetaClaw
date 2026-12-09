"""Cross-interpreter retained source replay; never runs an extraction engine."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from metaclaw_solvers.rfic_array import extraction_control_fixtures as subject
from metaclaw_solvers.rfic_array.tests.test_extraction_control_fixtures import retained_native_case


def test_native_stage_producer_serialization_reopens_in_independent_interpreter(tmp_path):
    _,raw,saved,devices,deck=retained_native_case()
    source=tmp_path/'source.json'
    source.write_text(json.dumps(dict(raw=raw,saved=saved,devices=devices,deck=str(deck))),encoding='utf-8')
    script='''import json,sys
from pathlib import Path
from metaclaw_solvers.rfic_array.extraction_control_fixtures import stage_relation
r=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
v=stage_relation(r['raw'],r['saved'],source_devices=r['devices'],source_dbu_um=.001,deck=Path(r['deck']))
with Path(sys.argv[2]).open('x',encoding='utf-8') as f:json.dump(v,f,sort_keys=True)
'''
    before=source.read_bytes();outputs=[]
    for seed in ('1','2','3'):
        target=tmp_path/('process-'+seed+'.json')
        env=dict(os.environ,PYTHONHASHSEED=seed)
        # This tests Python's independent set-order initialization, not any
        # content digest. Children inherit the root worker's owned process tree.
        env['PYTHONPATH']=str(Path(__file__).resolve().parents[3])
        subprocess.run([sys.executable,'-c',script,str(source),str(target)],env=env,check=True,capture_output=True)
        outputs.append(target.read_bytes())
    assert outputs[0]==outputs[1]==outputs[2]
    assert source.read_bytes()==before
    record=json.loads(outputs[0])
    assert record['status']=='SOURCE_WL_GRAPH_AND_TERMINAL_SUPPORT_MATCH'
    assert record['strict_inventory_replay_promoted'] is False
    keys=[(d['raw_locator']['circuit_name'],d['name']) for d in record['projected_saved_devices']]
    assert keys==sorted(keys) and len(keys)==len(set(keys))==len(devices)


@pytest.mark.parametrize('side',('raw','saved'))
@pytest.mark.parametrize('mutation',('duplicate','foreign','missing','malformed'))
def test_deterministic_stage_does_not_hide_invalid_device_members(side,mutation):
    _,raw,saved,devices,deck=retained_native_case()
    record=raw if side=='raw' else saved
    if mutation=='duplicate':record['devices'].append(deepcopy(record['devices'][0]))
    elif mutation=='foreign':
        row=deepcopy(record['devices'][0]);row['name']='foreign';row['id']='foreign';record['devices'].append(row)
    elif mutation=='missing':record['devices'].pop()
    else:record['devices'][0]['raw_locator']['circuit_name']=None
    try:
        result=subject.stage_relation(raw,saved,source_devices=devices,source_dbu_um=.001,deck=deck)
    except (ValueError,TypeError):return
    assert result['status']=='NOT_ESTABLISHED' and result['issues']


@pytest.mark.parametrize('side',('raw','saved'))
def test_missing_device_with_consistent_remaining_queries_still_rejected(side):
    _,raw,saved,devices,deck=retained_native_case()
    record=raw if side=='raw' else saved
    removed=record['devices'].pop()['id']
    record['terminal_observations']=[q for q in record['terminal_observations'] if q['device_id']!=removed]
    result=subject.stage_relation(raw,saved,source_devices=devices,source_dbu_um=.001,deck=deck)
    assert result['status']=='NOT_ESTABLISHED'
    assert 'DEVICE_IDENTITY_CHANGED' in result['issues']


def test_dangling_terminal_query_fails_at_stage_identity_boundary():
    _,raw,saved,devices,deck=retained_native_case()
    saved['terminal_observations'][0]['device_id']='absent_device'
    with pytest.raises(ValueError,match='absent native device'):
        subject.stage_relation(raw,saved,source_devices=devices,source_dbu_um=.001,deck=deck)
