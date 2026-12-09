"""Finite owned transport helpers, no dispatch on import."""
from datetime import datetime,timezone
from pathlib import Path,PurePosixPath
import json,shlex,stat,time
from .candidate_gpu_contract60 import validate_cleanup

def now():return datetime.now(timezone.utc).isoformat(timespec='milliseconds')
def save(path,value):
 with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
def remaining(deadline,maximum=15):
 left=deadline-time.monotonic()
 if left<=0:raise TimeoutError('Finite operation phase deadline')
 return min(maximum,left)
def remote_tree(sftp,path,prefix='',*,deadline,depth=0):
 if depth>6:raise MemoryError('Remote artifact directory depth exceeded')
 remaining(deadline)
 rows=[]
 for item in sftp.listdir_attr(path):
  name=item.filename
  if name in ('.','..') or '/' in name or '\\' in name:raise ValueError('Unsafe remote artifact name')
  remaining(deadline)
  if len(rows)>2048:raise MemoryError('Remote artifact count exceeded')
  child=path+'/'+name;relative=prefix+name
  if stat.S_ISLNK(item.st_mode):raise ValueError('Remote symlink forbidden')
  if stat.S_ISDIR(item.st_mode):rows.extend(remote_tree(sftp,child,relative+'/',deadline=deadline,depth=depth+1))
  elif stat.S_ISREG(item.st_mode):rows.append((relative,item.st_size))
  else:raise ValueError('Remote artifact must be regular')
 return rows
def download_evidence(client,remote,out,deadline,*,limit_bytes):
 import paramiko
 sftp=paramiko.SFTPClient.from_transport(client.get_transport(),window_size=64*2**20,max_packet_size=2**20);transfers=[]
 try:
  sftp.get_channel().settimeout(remaining(deadline))
  rows=remote_tree(sftp,remote,deadline=deadline)
  total=sum(size for _,size in rows)
  if total>limit_bytes or len(rows)>2048:raise MemoryError('Remote complete artifact inventory exceeds actual allocation')
  selected=[(name,size) for name,size in rows if name not in ('original.apf','mixed-local.bin','generic-apf')]
  for name,size in sorted(selected,key=lambda x:(x[0].endswith('.bin'),x[0])):
   sftp.get_channel().settimeout(remaining(deadline))
   local=out/'remote'/Path(*PurePosixPath(name).parts);local.parent.mkdir(parents=True,exist_ok=True)
   if local.exists():raise FileExistsError('Fresh evidence download must not overwrite earlier files')
   partial=local.with_name(local.name+'.partial')
   if partial.exists():raise FileExistsError('Preserve partial download; no overwrite/retry')
   def progress(done,expected):remaining(deadline)
   sftp.get(remote+'/'+name,str(partial),callback=progress,prefetch=True,max_concurrent_prefetch_requests=64)
   if partial.stat().st_size!=size:raise RuntimeError('Downloaded byte count differs')
   partial.rename(local);transfers.append(dict(path=name,bytes=size))
  return dict(completed_at=now(),complete=True,transfers=transfers,download_bytes=sum(x['bytes'] for x in transfers))
 finally:sftp.close()
def cleanup_owned(connect,remote,out,maximum=60):
 deadline=time.monotonic()+maximum;result=dict(all_owned_processes_gone=False,status='unverified')
 try:
  with connect() as client:
   command='env PYTHONPATH='+shlex.quote(remote+'/python')+' python3 -B -m metaclaw_solvers.rfic_inverse.candidate_gpu_ownership60 '+shlex.quote(remote)+' cancel 5'
   _,stdout,stderr=client.exec_command(command,timeout=remaining(deadline,12))
   raw=stdout.read(2**20);error=stderr.read(65536).decode(errors='replace');status=stdout.channel.recv_exit_status()
   if raw:
    decoded=json.loads(raw)
    if not isinstance(decoded,dict):raise ValueError('Original cleanup object required')
    result=decoded
   result['remote_returncode']=status
   if error:result['remote_stderr']=error
  validate_cleanup(result)
 except BaseException as exc:result.update(error=type(exc).__name__,message=str(exc),status='cleanup-unverified')
 save(out/'cleanup.json',result)
 return result

