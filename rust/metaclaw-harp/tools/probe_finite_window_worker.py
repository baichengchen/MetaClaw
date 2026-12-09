"""Exercise the Rust finite-window worker and original output contract.

Run inside the existing one-thread 256 MiB/120 s owned process supervisor.
No original eigensolver, full-grid solver, GPU, or native compiler is launched.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
from time import perf_counter

import numpy as np
from metaclaw_core.finite_window_contract import validate_result


OWNERS = []

def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


class Worker:
    def __init__(self, binary, config, root, name):
        self.events = queue.Queue()
        self.path = root/name
        self.log = (root/(name+'.jsonl')).open('x', encoding='utf-8')
        self.stderr = (root/(name+'.stderr')).open('x', encoding='utf-8')
        self.started = perf_counter()
        self.process = subprocess.Popen([str(binary),str(config),str(self.path)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.stderr, text=True, encoding='utf-8', bufsize=1)
        OWNERS.append(self)
        def read():
            try:
                for line in self.process.stdout:
                    self.log.write(line); self.log.flush()
                    self.events.put(json.loads(line))
            except Exception as exc:
                self.events.put(dict(event='reader_failure',error=repr(exc)))
        self.reader = threading.Thread(target=read,daemon=True); self.reader.start()
        self.ready = self.event('ready')
        assert self.ready['pid'] == self.process.pid
        assert self.ready['worker_profile'] == 'finite_window_cpu'
        self.startup_s = perf_counter()-self.started

    def send(self, value):
        self.process.stdin.write(json.dumps(value)+'\n'); self.process.stdin.flush()

    def event(self, expected):
        event=self.events.get(timeout=35)
        assert event['event']==expected, event
        return event

    def close(self, explicit=True):
        if explicit: self.send(dict(command='close'))
        else: self.process.stdin.close()
        event=self.event('closed')
        assert event['owned_numerical_resources_released'] and event['gpu_context_created'] is False
        assert self.process.wait(timeout=10)==0
        self.reader.join(timeout=2);assert not self.reader.is_alive()
        self.process.stdout.close()
        if explicit: self.process.stdin.close()
        self.log.close();self.stderr.close()
        assert json.loads((self.path/'CLOSED.json').read_text(encoding='utf-8'))==event
        return event


def verify(worker, event, query, expected):
    result=event['result']; validate_result(query,result)
    directory=Path(event['output_directory'])
    assert directory.samefile(worker.path/event['request_id'])
    assert json.loads((directory/'RESULT.json').read_text(encoding='utf-8'))==result
    delivery=json.loads((directory/'DELIVERY.json').read_text(encoding='utf-8'))
    assert delivery==event['delivery']==json.loads((directory/'complete.json').read_text(encoding='utf-8'))
    assert delivery['required_array_count']==8 and delivery['durable_file_contents_read_back']
    exact={}
    with np.load(directory/'payload.npz',allow_pickle=False) as payload:
        assert set(payload.files)=={'frequencies_hz','voltage','current','source_voltage','s11','impedance_ohm','impedance_pole','excitation_valid'}
        for key in payload.files:
            values=payload[key]
            if key in ('frequencies_hz','impedance_pole','excitation_valid'):
                reference=np.asarray(expected[key]);actual=np.asarray(result[key])
            else:
                def complex_array(pairs):
                    return np.array([complex(float('nan'),float('nan')) if pair is None else complex(*pair) for pair in pairs])
                reference=complex_array(expected[key]);actual=complex_array(result[key])
            assert np.array_equal(values,actual,equal_nan=True),key
            exact[key]=bool(np.array_equal(values,reference,equal_nan=True))
            assert exact[key],key
    assert result['numerical_work']['full_grid_steps']==0
    return dict(id=event['request_id'],fresh_solve_count=result['evidence']['fresh_solve_count'],
                all_eight_arrays_exact=exact,factor_cache_hit=result['evidence']['numerical_provenance']['factor_cache_hit'],
                numerical_timings_s=result['timings_s'],complete_evaluation_wall_s=result['complete_evaluation_wall_s'],
                request_to_result_readback_s=delivery['request_to_result_readback_s'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('binary','model','bundle','expected','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(exist_ok=False)
    bundle=json.loads(a.bundle.read_text(encoding='utf-8'))
    config=dict(schema='metaclaw.finite-window-worker-config/1',package_identity='original-window-source01',
        model_path=str(a.model.resolve()),bundle_path=str(a.bundle.resolve()),family_id=bundle['family_id'],
        mode='reduced',implementation='whole_device_window',device='cpu',precision='float64',
        limits=dict(artifact_bytes=64*2**20,array_bytes=64*2**20,model_workspace_bytes=64*2**20,
                    window_workspace_bytes=128*2**20,maximum_rank=256,maximum_samples=100000,
                    output_bytes=32*2**20,maximum_queries=20,query_seconds=20.,session_seconds=75.))
    config_path=a.output/'CONFIG.json';write(config_path,config)
    expected=json.loads(a.expected.read_text(encoding='utf-8'))
    base=dict(schema='metaclaw.harp-finite-window-query/1',family_id=bundle['family_id'],width_mm=10.,
              frequencies_hz=bundle['contract']['frequencies_hz'],accuracy_policy='validated_points',expected_evaluations=4)
    worker=Worker(a.binary,config_path,a.output,'resident01');rows=[]
    for index,row in enumerate(expected['rows']):
        query=dict(base,width_mm=row['width_mm']);identity='query'+str(index)
        worker.send(dict(command='solve',request_id=identity,query=query))
        event=worker.event('result');rows.append(verify(worker,event,query,row))
        assert rows[-1]['fresh_solve_count']==index+1
    assert rows[1]['factor_cache_hit']
    refusals=[]
    for index,width in enumerate((10.2,11.6,10.1)):
        identity='refusal'+str(index)
        worker.send(dict(command='solve',request_id=identity,query=dict(base,width_mm=width)))
        event=worker.event('failed');assert event['fresh_solve_count_after']==4
        assert not (worker.path/identity/'complete.json').exists();refusals.append(event)
    worker.send(dict(command='solve',request_id='cancel01',query=base))
    worker.send(dict(command='cancel',request_id='cancel01'))
    worker.event('cancel_requested');cancelled=worker.event('failed')
    assert cancelled['fresh_solve_count_after']==4 and not (worker.path/'cancel01/complete.json').exists()
    worker.send(dict(command='solve',request_id='recovery01',query=base))
    recovery=verify(worker,worker.event('result'),base,expected['rows'][0]);assert recovery['fresh_solve_count']==5
    closed=worker.close();assert closed['fresh_solve_count']==5 and closed['reason']=='explicit'
    # The same shared protocol must close on EOF, with zero numerical queries.
    eof=Worker(a.binary,config_path,a.output,'eof01');eof_closed=eof.close(False)
    assert eof_closed['fresh_solve_count']==0 and eof_closed['reason']=='stdin_eof_or_protocol_failure'
    # Unsupported original alternatives must refuse before loading a family.
    bad=dict(config,mode='adaptive');bad_path=a.output/'UNSUPPORTED_CONFIG.json';write(bad_path,bad)
    refusal=subprocess.run([str(a.binary),str(bad_path),str(a.output/'unsupported01')],capture_output=True,text=True,encoding='utf-8',timeout=5)
    (a.output/'unsupported.stdout').write_text(refusal.stdout,encoding='utf-8')
    (a.output/'unsupported.stderr').write_text(refusal.stderr,encoding='utf-8')
    assert refusal.returncode!=0 and not (a.output/'unsupported01').exists()
    result=dict(passed=True,rows=rows,recovery=recovery,refusals=refusals,cancelled=cancelled,
                explicit_close=closed,eof_close=eof_closed,original_result_contract_passed=True,
                all_eight_durable_arrays_match_retained_rust=True,startup_to_ready_s=worker.startup_s,
                full_grid_steps=0,gpu_calls=0,physical_convergence='not_established',
                scope='source worker and output compatibility; no installed or whole-antenna qualification')
    write(a.output/'RESULT.json',result)
    print(json.dumps(dict(passed=True,fresh_queries=5,eof_queries=0,all_eight_arrays_exact=True)))


if __name__=='__main__':
    try:
        main()
    finally:
        # Exact Popen handles only. A failed test never detaches its worker.
        for owner in OWNERS:
            if owner.process.poll() is None:
                try:
                    owner.send(dict(command='close'))
                    owner.process.wait(timeout=10)
                except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                    owner.process.kill(); owner.process.wait(timeout=10)
                write(owner.path.parent/(owner.path.name+'-FAILURE_CLEANUP.json'),dict(pid=owner.process.pid,exit_code=owner.process.returncode,test_failed=True))
            if not owner.log.closed:
                owner.reader.join(timeout=2)
                owner.log.close(); owner.stderr.close()

