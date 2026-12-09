"""Exact Linux owned-process identities and bounded cleanup for this control.

The controller supplies only its fresh task directory, never an arbitrary PID.
This module is also importable for pure identity controls without any signals.
"""
from datetime import datetime, timezone
import json, os, signal, sys, time
from pathlib import Path
from .candidate_gpu_contract60 import REMOTE_PARENT, REMOTE_PREFIX

def parse_identity(pid, stat_text, uid):
    fields=stat_text.rsplit(') ',1)[1].split()
    return dict(pid=int(pid),parent_pid=int(fields[1]),group_id=int(fields[2]),session_id=int(fields[3]),
        start_ticks=int(fields[19]),uid=int(uid),state=fields[0])

def identity(pid):
    try:
        p=Path('/proc')/str(pid)
        return parse_identity(pid,(p/'stat').read_text(),p.stat().st_uid)
    except (FileNotFoundError,ProcessLookupError):return None

def same_identity(actual,expected):
    return actual is not None and all(actual[k]==expected[k] for k in ('pid','start_ticks','uid','group_id','session_id'))

def process_roster():
    result=[]
    for path in Path('/proc').iterdir():
        if path.name.isdecimal():
            item=identity(int(path.name))
            if item is not None and item['state']!='Z':result.append(item)
    return result

def read_owned(root):
    record=json.loads((root/'supervisor-identity.json').read_text())
    if record['root']!=str(root) or record['identity']['uid']!=os.getuid():
        raise ValueError('Exact task root and current owned UID required')
    expected=record['identity'];actual=identity(expected['pid'])
    if actual is not None and actual['state']!='Z' and not same_identity(actual,expected):
        raise ValueError('Supervisor PID was reused; refuse any signal')
    if actual is not None and actual['state']!='Z':
        try:command=(Path('/proc')/str(actual['pid'])/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,ProcessLookupError):command=[]
        if b'metaclaw_solvers.rfic_inverse.candidate_gpu_remote60' not in command or str(root).encode() not in command:
            # SIGKILL can empty cmdline before /proc disappears. Recheck the
            # exact creation identity and zombie state before refusing. Linux
            # may report transient R/X with an empty cmdline during teardown.
            current=identity(expected['pid'])
            transition_deadline=time.monotonic()+.1
            while command in ([],[b'']) and same_identity(current,expected) and current['state']!='Z' and time.monotonic()<transition_deadline:
                time.sleep(.005);current=identity(expected['pid'])
            if current is not None and current['state']!='Z':
                raise ValueError('Exact immutable supervisor command required')
            actual=current
    children=[]
    for path in root.glob('owned-child-*.json'):
        child=json.loads(path.read_text())
        if child['identity'] is None:
            if child.get('already_reaped_return_code')!=0:raise ValueError('Fast child lacks successful OS wait')
        else:children.append(child['identity'])
    roster=process_roster();groups={x['group_id'] for x in children}
    # A stopped live owner may have just launched a child before writing its
    # record. Capture this narrow parent-child relation before any cancellation.
    for item in roster:
        if (actual is not None and same_identity(actual,expected) and item['parent_pid']==expected['pid']
                and item['start_ticks']>=expected['start_ticks'] and item['uid']==expected['uid']):
            if item['group_id']!=item['pid'] or item['session_id']!=item['pid']:
                raise ValueError('Unrecognized direct-child session; refuse broad cleanup')
            if item['pid'] not in {x['pid'] for x in children}:children.append(item);groups.add(item['group_id'])
    live_children=[]
    for child in children:
        leader=identity(child['pid'])
        if leader is not None and leader['state']!='Z' and not same_identity(leader,child):
            raise ValueError('Owned child PID was reused; refuse any group signal')
        members=[x for x in roster if x['group_id']==child['group_id']]
        if any(x['uid']!=child['uid'] or x['session_id']!=child['session_id'] or x['start_ticks']<child['start_ticks'] for x in members):
            raise ValueError('Group membership contradicts retained creation identity')
        live_children.extend(members)
    return dict(supervisor=expected,supervisor_alive=actual is not None and actual['state']!='Z',
        child_records=children,live_children=live_children,all_owned_processes_gone=not live_children and (actual is None or actual['state']=='Z'))

def main():
    root=Path(sys.argv[1]).resolve(strict=True);mode=sys.argv[2];maximum=float(sys.argv[3]);start=time.monotonic()
    if (root.parent!=Path(REMOTE_PARENT) or not root.name.startswith(REMOTE_PREFIX)
            or mode not in ('verify','cancel') or not 0<maximum<=5):raise ValueError('Closed owned cleanup request')
    before=read_owned(root);cancelled=[]
    if mode=='cancel' and not before['all_owned_processes_gone']:
        owner=before['supervisor'];current=identity(owner['pid'])
        if same_identity(current,owner) and current['state']!='Z':
            try:os.kill(owner['pid'],signal.SIGSTOP)
            except ProcessLookupError:pass
        # Owner is stopped before the second snapshot: no later child launch
        # can race this exact-group cancellation roster.
        try:
            held=read_owned(root)
            for child in held['child_records']:
                members=[x for x in held['live_children'] if x['group_id']==child['group_id']]
                if members:
                    try:os.killpg(child['group_id'],signal.SIGKILL)
                    except ProcessLookupError:pass
                    cancelled.append(dict(group=child['group_id'],members=members))
            current=identity(owner['pid'])
            if same_identity(current,owner) and current['state']!='Z':
                try:os.kill(owner['pid'],signal.SIGKILL)
                except ProcessLookupError:pass
        finally:
            # An identity refusal must not strand a successfully stopped
            # watchdog. Resume only that exact original process identity.
            current=identity(owner['pid'])
            if same_identity(current,owner) and current['state'] in ('T','t'):
                try:os.kill(owner['pid'],signal.SIGCONT)
                except ProcessLookupError:pass
    after=read_owned(root)
    while not after['all_owned_processes_gone'] and time.monotonic()-start<maximum-.1:
        time.sleep(.02);after=read_owned(root)
    result=dict(mode=mode,utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),elapsed_seconds=time.monotonic()-start,
        before=before,after=after,cancelled_groups=cancelled,all_owned_processes_gone=after['all_owned_processes_gone'])
    print(json.dumps(result),flush=True)
    if not after['all_owned_processes_gone']:raise SystemExit(1)

if __name__=='__main__':main()
