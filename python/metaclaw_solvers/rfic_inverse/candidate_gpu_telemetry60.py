"""Preserve slow GPU telemetry and classify it against the live owned child."""
from datetime import datetime,timezone
import json

def record_sample(root,value):
 path=root/'gpu-watchdog-observations.jsonl';line=json.dumps(dict(observed_at=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),**value))+'\n'
 if len(line.encode('utf8'))>256*2**10 or path.exists() and path.stat().st_size+len(line.encode('utf8'))>4*2**20:raise MemoryError('GPU observation evidence cap')
 with path.open('a',encoding='utf8') as f:f.write(line);f.flush()

def inspect_sample(root,child,who,baseline,before_members,deadline,*,sample_gpu,owned_members,same_identity,device_bytes):
 """Return a current usage or completed-child observation; never signal a PID.

 The native return code is still read by the caller's wait(), and every owned
 descendant is still closed by the existing independent cleanup. A recorded
 post-exit telemetry change never implies why an earlier unrecorded run failed.
 """
 before_ids={v['pid'] for v in before_members}
 try:sampled=sample_gpu(deadline)
 except BaseException as error:
  code=child.poll()
  record_sample(root,dict(event='gpu_probe_exception',native_exit_code=code,owned_before=before_members,error=dict(type=type(error).__name__,message=str(error)),policy='enforce_while_native_alive' if code is None else 'post_exit_observation'))
  if code is None:raise
  return dict(native_exit_code=code,owned_bytes=0)
 code=child.poll()
 if code is not None:
  record_sample(root,dict(event='post_exit_gpu_sample',native_exit_code=code,owned_before=before_members,sampled=sampled,policy='post_exit_observation'))
  return dict(native_exit_code=code,owned_bytes=0)
 # /proc ownership captured before nvidia-smi can become stale while the
 # subprocess runs. Re-enumerate only this exact original group afterwards.
 try:after_members=owned_members(who)
 except BaseException as error:
  code=child.poll()
  record_sample(root,dict(event='owned_roster_exception_after_gpu_sample',native_exit_code=code,owned_before=before_members,sampled=sampled,
   error=dict(type=type(error).__name__,message=str(error)),policy='enforce_while_native_alive' if code is None else 'post_exit_observation'))
  if code is None:raise
  return dict(native_exit_code=code,owned_bytes=0)
 after_ids={v['pid'] for v in after_members}
 own=0;problem=None
 for app in sampled['applications']:
  if app['pid'] in after_ids:own+=app['bytes']
  elif app['pid'] in baseline and same_identity(app['identity'],baseline[app['pid']]['identity']):
   if app['bytes']>baseline[app['pid']]['bytes']+2**30:problem='Preserved videoGen became active; cancelling owned native only'
  else:problem='New foreign GPU workload; cancelling owned native only'
 if own>device_bytes:problem='Owned GPU allocation cap'
 # A second status read covers native exit during /proc enumeration or the
 # sample classification. Preserve the sample before any live-work refusal.
 code=child.poll()
 if problem is not None or code is not None or before_ids!=after_ids:
  record_sample(root,dict(event='unexpected_gpu_sample' if problem else 'ownership_transition_gpu_sample',native_exit_code=code,
   owned_before=before_members,owned_after=after_members,sampled=sampled,problem=problem,
   policy='enforce_while_native_alive' if code is None else 'post_exit_observation'))
 if code is not None:return dict(native_exit_code=code,owned_bytes=own)
 if problem:
  if problem=='Owned GPU allocation cap':raise MemoryError(problem)
  raise RuntimeError(problem)
 return dict(native_exit_code=None,owned_bytes=own)
