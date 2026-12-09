"""Closed trusted PCB observation resource. No SimIR, ENV search or solve authority.

Installed resources use the existing suite receipt/roster. Private resources
require an explicit Python constructor; public physical requests carry neither.
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import stat
import time

SCHEMA='metaclaw.pcb3d-runtime-resource/1'
MEMBER='hfss/pcb3d/rust/pcb3d-observation.exe'
OWNER='hfss_profile'
MAX_BINARY=16<<20
ABI={
    'schema':'metaclaw.pcb3d-observation-capabilities/1','implementation':'single-rust-solver',
    'request_schema':'metaclaw.pcb3d-observation-request/2','result_schema':'metaclaw.pcb3d-observation-result/2',
    'operations':['matrix_refinement','compare_operators','roster','raw_network','network_admission','validate_channels',
        'initial_sources','plan','loss_total','integrate','reduce','reduce_baths','quadrature'],
    'maximum_request_bytes':8<<20,'maximum_result_bytes':16<<20,'maximum_channel_bytes':8<<20,'field_channels':12,
    'quadrature_counts':[64,128,256,512],'frequencies_hz':[1e8,1e9,2e9,4e9,6e9,8e9,10e9,12e9,14e9,14.01e9],
    'field_convention':'HFSS-FieldsCalculator-peak:+jwt','native_authority_verified':False,'physical_qualified':False}

def require(value,message):
    if not value:raise ValueError('PCB observation resource: '+message)

def exact(actual,expected):
    if type(actual)is not type(expected):return False
    if isinstance(expected,dict):return set(actual)==set(expected)and all(exact(actual[k],v)for k,v in expected.items())
    if isinstance(expected,list):return len(actual)==len(expected)and all(exact(a,b)for a,b in zip(actual,expected))
    return actual==expected

def plain(value,*,directory=False):
    p=Path(value).absolute()
    require(p==p.resolve(),'canonical resource path required')
    for part in [*reversed(p.parents),p]:
        info=part.lstat()
        require(not stat.S_ISLNK(info.st_mode)and not getattr(info,'st_file_attributes',0)&0x400,'resource path/ancestor is aliased')
    require(p.is_dir()if directory else p.is_file(),'resource path type differs')
    return p

def regular(value,maximum):
    p=plain(value);info=p.stat()
    require(stat.S_ISREG(info.st_mode)and info.st_nlink==1 and 0<info.st_size<=maximum,'bounded single-link resource required')
    return p,info

def load(value,maximum):
    p,before=regular(value,maximum)
    def pairs(values):
        result={}
        for key,item in values:
            require(key not in result,'duplicate metadata field');result[key]=item
        return result
    raw=p.read_bytes();after=p.stat()
    require((before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns)
        and len(raw)==before.st_size,'resource metadata changed during read')
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:require(False,'nonfinite metadata'))

def binary(value):
    p,info=regular(value,MAX_BINARY)
    with p.open('rb')as stream:magic=stream.read(2)
    require(magic==b'MZ','Windows observation executable required')
    return p,info

def _installed(root,managed_descriptor):
    root=plain(root,directory=True)
    profile=plain(managed_descriptor['profile_root'],directory=True)
    require(profile.parent.name in('python-runtime','hfss-runtime')and profile.parent.parent==root,
            'managed profile does not belong to trusted installation')
    suite=plain(root/'metaclaw-suite',directory=True)
    receipt=load(suite/'SUITE_INSTALL.json',65536);package=load(suite/'SUITE_PACKAGE.json',256<<10)
    require(receipt.get('schema')=='metaclaw.suite-install/1'and package.get('schema')=='metaclaw.suite-package/1'
        and receipt.get('product')==package.get('product')=='MetaClaw'
        and receipt.get('version')==package.get('version')and type(receipt.get('enabled'))is bool
        and plain(receipt['slot'],directory=True)==suite,'installed suite identity differs')
    require(type(receipt.get('payload'))is list and receipt['payload'].count(MEMBER)==1
        and type(package.get('resources'))is list and package['resources'].count(MEMBER)==1,
        'exact helper is not a declared suite resource')
    records=package.get('files');require(type(records)is list and len(records)<=2048,'bounded package roster required')
    matching=[r for r in records if type(r)is dict and r.get('path')==MEMBER]
    require(len(matching)==1 and set(matching[0])=={'path','bytes'}and type(matching[0]['bytes'])is int,
            'unique helper file record required')
    bindings=load(suite/'bindings'/'suite-services.json',65536)
    require(type(bindings.get(OWNER))is dict and bindings[OWNER].get('worker')=='@package/bin/metaclaw-hfss-native.exe',
            'helper lacks its hfss_profile package owner')
    p,info=binary(suite/MEMBER)
    require(info.st_size==matching[0]['bytes'],'installed helper size differs from package')
    return p,dict(installation_root=str(root),suite_root=str(suite),version=receipt['version'])

def installed_binding(installation_root,managed_descriptor):
    path,package=_installed(installation_root,managed_descriptor)
    return dict(schema=SCHEMA,provider='installed_suite',member=MEMBER,source_path=str(path),owner=OWNER,package=package)

@dataclass(frozen=True)
class TrustedPrivateResource:
    record:dict

def private_binding(path):
    path,_=binary(path)
    return TrustedPrivateResource(dict(schema=SCHEMA,provider='trusted_private',member=MEMBER,
        source_path=str(path),owner=OWNER,package=None))

def validate_binding(record,*,managed_descriptor=None,allow_private=False):
    require(type(record)is dict and set(record)=={'schema','provider','member','source_path','owner','package'}
        and record['schema']==SCHEMA and record['member']==MEMBER and record['owner']==OWNER,'closed resource binding differs')
    if record['provider']=='installed_suite':
        context=record['package']
        require(type(context)is dict and set(context)=={'installation_root','suite_root','version'}
            and managed_descriptor is not None,'trusted installed context required')
        path,actual=_installed(context['installation_root'],managed_descriptor)
        require(actual==context and str(path)==record['source_path'],'installed resource context drift')
    else:
        require(record['provider']=='trusted_private'and allow_private is True and record['package']is None,
                'private provider requires explicit trusted launcher authority')
        path,_=binary(record['source_path'])
    return path

def describe(path,*,scratch):
    """Existing original-Job primitive; source diagnostic, never a license probe.

    Output is polled and refused above16KiB; this is not a hard filesystem quota.
    Raw logs and actual failure/drain observations remain on refusal.
    """
    from metaclaw_core.owned_process import WindowsOwnedProcess
    path,_=binary(path);scratch=Path(scratch).absolute();plain(scratch.parent,directory=True)
    require(not scratch.exists()and not scratch.is_symlink(),'create-only ABI scratch required');scratch.mkdir()
    output=scratch/'stdout.json';errors=scratch/'stderr.log';owner=None;forced=False;failure=None
    started=time.monotonic();receipt={};actors={}
    env={k:os.environ[k]for k in('SYSTEMROOT','WINDIR')if k in os.environ}
    env.update(TEMP=str(scratch),TMP=str(scratch))
    try:
        with output.open('xb')as out,errors.open('xb')as err:
            owner=WindowsOwnedProcess([str(path),'--describe-json'],cwd=scratch,env=env,stdout=out,stderr=err,
                max_memory_bytes=128<<20,creationflags=0x08000000)
            def observe_actors():
                import ctypes
                from ctypes import wintypes
                api=ctypes.WinDLL('kernel32',use_last_error=True)
                api.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];api.OpenProcess.restype=wintypes.HANDLE
                api.QueryFullProcessImageNameW.argtypes=[wintypes.HANDLE,wintypes.DWORD,wintypes.LPWSTR,ctypes.POINTER(wintypes.DWORD)]
                api.CloseHandle.argtypes=[wintypes.HANDLE]
                for pid in owner.process_ids():
                    if pid in actors:continue
                    handle=api.OpenProcess(0x1000,False,pid)
                    if not handle:continue
                    try:
                        name=ctypes.create_unicode_buffer(32768);length=wintypes.DWORD(len(name))
                        if api.QueryFullProcessImageNameW(handle,0,name,ctypes.byref(length)):
                            actors[pid]=dict(pid=pid,executable=name.value,actual_original_job_member=True,control_authority=False)
                    finally:api.CloseHandle(handle)
            observe_actors()
            while owner.poll()is None:
                observe_actors()
                require(time.monotonic()-started<=5,'ABI diagnostic timed out')
                require(output.stat().st_size<=16384 and errors.stat().st_size<=16384,'ABI output limit exceeded')
                time.sleep(.01)
            deadline=time.monotonic()+1
            while owner.tree_status()['active_processes']and time.monotonic()<deadline:observe_actors();time.sleep(.01)
            require(owner.tree_status()['active_processes']==0,'ABI descendants did not drain')
            receipt=dict(pid=owner.pid,created_suspended=owner.created_suspended,assigned_before_resume=owner.assigned_before_resume,
                exit_code=owner.poll(),terminal_tree=owner.tree_status(),resources=owner.resource_usage(),normal_tree_empty=True)
            require(owner.poll()==0,'ABI helper returned failure')
        require(errors.stat().st_size<=16384 and not errors.read_bytes().strip(),'ABI stderr is not empty')
        value=load(output,16384)
        require(exact(value,ABI),'exact observation source ABI differs')
        return dict(accepted=True,capabilities=value,execution=receipt,physical_qualified=False,native_authority_verified=False)
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error));raise
    finally:
        if owner is not None:
            if owner.poll()is None or owner.tree_status()['active_processes']:
                owner.terminate();forced=True;owner.wait(timeout=5)
            receipt.update(exit_code=owner.poll(),terminal_tree=owner.tree_status(),resources=owner.resource_usage(),forced_termination=forced)
            owner.close()
        receipt.update(failure=failure,wall_s=time.monotonic()-started,native_or_solver_startup=False,
            observed_job_actors=list(actors.values()),
            stdout_limit_bytes=16384,stderr_limit_bytes=16384,output_limit_semantics='live polling/refusal; no hard filesystem quota')
        (scratch/'execution.json').write_text(json.dumps(receipt,indent=2,allow_nan=False))

def support(record,*,scratch,managed_descriptor=None,allow_private=False):
    path=validate_binding(record,managed_descriptor=managed_descriptor,allow_private=allow_private)
    proof=describe(path,scratch=scratch)
    return {MEMBER:path},proof

def verify_bound(bound_runtime,backend,*,scratch):
    path,_=backend.retained_bound_member(bound_runtime,MEMBER)
    return describe(path,scratch=scratch)
