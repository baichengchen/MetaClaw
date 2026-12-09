"""Bounded test-only future mode worker protocol; no production Python caller.

An outer WindowsOwnedProcess owns this harness and its child. This script never
selects a process by name and never reuses a saved result as a fresh solve.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

import numpy as np
import psutil


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=Path, required=True)
    parser.add_argument('--fields', type=Path, required=True)
    parser.add_argument('--local', type=Path, required=True)
    parser.add_argument('--hybrid', type=Path, required=True)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve(); out.mkdir(exist_ok=False)
    request = json.loads(args.request.read_text(encoding='utf-8'))
    command = [str(args.worker.resolve()), str(args.fields.resolve()), str(out/'session'), '0',
               str(args.local.resolve()), str(args.hybrid.resolve()), str(64*2**20)]
    started = time.perf_counter()
    rows = []; events = queue.Queue(); failure = None; closed = None; observed_steps = {}
    with (out/'stderr.log').open('w', encoding='utf-8') as stderr, (out/'events.jsonl').open('w', encoding='utf-8') as log:
        child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                 text=True, encoding='utf-8', cwd='D:/GitHub/MetaClaw',
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        owner = psutil.Process(child.pid)
        identity = dict(pid=child.pid, creation_time=owner.create_time(), executable=owner.exe(), command=command)
        save(out/'OWNER.json', identity)
        print(json.dumps({'event': 'owned_worker', **identity}), flush=True)

        def read():
            for line in child.stdout:
                log.write(line); log.flush()
                try: events.put(json.loads(line))
                except ValueError: events.put({'event': 'invalid_frame', 'line': line})
            events.put({'event': 'eof'})
        thread = threading.Thread(target=read, daemon=True); thread.start()

        def send(value):
            child.stdin.write(json.dumps(value)+'\n'); child.stdin.flush()

        def next_event():
            remaining = 105-(time.perf_counter()-started)
            if remaining <= 0: raise TimeoutError('105 second inner deadline')
            return events.get(timeout=remaining)

        try:
            ready = next_event()
            if ready.get('event') != 'ready' or ready.get('implementation_revision') != 'rust-scene-local-modes-20261013-r1':
                raise RuntimeError('wrong future worker identity: '+str(ready))
            save(out/'READY.json', ready)
            for number, name in enumerate(('first', 'repeat', 'cancel', 'recovery')):
                before = time.perf_counter(); send({'command':'solve','request_id':name,'model':request})
                cancelled = False; maximum_steps = 0
                while True:
                    event = next_event()
                    if event.get('event') == 'progress':
                        maximum_steps = max(maximum_steps,event.get('completed_steps_total',0))
                        observed_steps[name]=maximum_steps
                        if name == 'cancel' and not cancelled:
                            send({'command':'cancel','request_id':name}); cancelled=True
                    if event.get('event') in ('failed','eof','invalid_frame','refused'):
                        raise RuntimeError('worker refusal/failure: '+str(event))
                    if event.get('event') == 'result':
                        value=event['result']; expected='cancelled' if name=='cancel' else 'completed'
                        if value['status'] != expected: raise RuntimeError('wrong request terminal: '+str(value))
                        if name=='cancel':
                            if not cancelled or maximum_steps<=0 or value['dynamic_state_reset'] is not True:
                                raise RuntimeError('active cancellation was not proved')
                        else:
                            mode=value['mode_plan']
                            if mode['qualification_reused'] != (name!='first'): raise RuntimeError('proof reuse mismatch')
                            if not all(r['fresh_solve_counter']==1 and r['fresh_solve_counter_before']==0 and r['gpu_fence_verified'] for r in value['native_forwards']):
                                raise RuntimeError('fresh state/fence mismatch')
                            if any(r['allocated_device_bytes']>64*2**20 for r in value['native_forwards']):
                                raise RuntimeError('explicit allocation limit exceeded')
                        rows.append(dict(name=name, elapsed_s=time.perf_counter()-before,maximum_observed_steps=maximum_steps,result=value))
                        save(out/f'{name}.json',rows[-1]); break
            send({'command':'close'})
            while True:
                event=next_event()
                if event.get('event')=='closed': closed=event; break
                if event.get('event') in ('eof','failed'): raise RuntimeError('no explicit close: '+str(event))
            child.stdin.close()
            if child.wait(timeout=10)!=0: raise RuntimeError('worker exit failed')
            thread.join(timeout=2)
            if closed.get('gpu_fence_verified') is not True or closed.get('owned_resources_released') is not True:
                raise RuntimeError('close did not attest completion')
            arrays=[]
            for filename in ('native.npz','payload.npz'):
                with np.load(out/'session'/'first'/filename,allow_pickle=False) as reference:
                    for name in ('repeat','recovery'):
                        with np.load(out/'session'/name/filename,allow_pickle=False) as actual:
                            if actual.files != reference.files: raise RuntimeError('output roster differs')
                            checks={k:bool(np.array_equal(actual[k],reference[k])) for k in actual.files}
                            arrays.append(dict(file=filename,request=name,checks=checks))
                            if not all(checks.values()): raise RuntimeError('fresh outputs differ')
            save(out/'ARRAYS.json',arrays)
        except BaseException as error:
            failure=str(error)
            if child.poll() is None:
                try:
                    send({'command':'cancel'}); send({'command':'close'}); child.stdin.close(); child.wait(timeout=8)
                except (OSError,subprocess.TimeoutExpired): pass
        absent=not psutil.pid_exists(identity['pid']) or psutil.Process(identity['pid']).create_time()!=identity['creation_time']
        receipt=dict(status='pass' if failure is None and absent else 'fail',failure=failure,rows=rows,closed=closed,
                     owner=identity,worker_exit_code=child.poll(),owned_pid_absent=absent,
                     measured_steps=sum(observed_steps.values()), observed_steps_by_request=observed_steps,elapsed_s=time.perf_counter()-started,
                     scope='bounded contended correctness diagnostic; no physical accuracy or performance ranking')
        save(out/'RESULT.json',receipt)
        print(json.dumps({'status':receipt['status'],'receipt':str(out/'RESULT.json'),'steps':receipt['measured_steps'],'failure':failure}),flush=True)
        return 0 if receipt['status']=='pass' else 1


if __name__=='__main__': raise SystemExit(main())
