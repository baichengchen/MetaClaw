"""Isolated PRO6000 watchdog. Run only from the new explicit runner invocation."""
from datetime import datetime,timezone
from pathlib import Path
import csv,json,os,signal,shutil,subprocess,time,sys
from .candidate_gpu_contract60 import LIBRARY_DIRS,REMOTE_PARENT,REMOTE_PREFIX,admit_inputs,arguments,raw_artifact_roster,validate_plan
from .candidate_gpu_analysis60 import replay_candidate,admit_factor_record
from .candidate_gpu_ownership60 import identity,same_identity,process_roster,read_owned
from .candidate_gpu_telemetry60 import inspect_sample

def now():return datetime.now(timezone.utc).isoformat(timespec='milliseconds')
def save(root,name,value):
 with (root/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
def directory_bytes(root):
 total=0
 for base,dirs,files in os.walk(root):
  for name in dirs+files:
   p=Path(base)/name
   if p.is_symlink():raise RuntimeError('Symlink forbidden in isolated run')
  for name in files:total+=(Path(base)/name).stat().st_size
 return total
def mem_available():
 for line in Path('/proc/meminfo').read_text().splitlines():
  if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
 raise RuntimeError('MemAvailable missing')
def probe_seconds(deadline,maximum=8):
 remaining=deadline-time.monotonic()
 if remaining<=0:raise TimeoutError('Finite resource-probe phase deadline')
 return min(maximum,remaining)
def gpu(deadline):
 p=subprocess.run(['nvidia-smi','-i','0','--query-gpu=index,name,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=probe_seconds(deadline),check=True,start_new_session=True)
 rows=list(csv.reader(p.stdout.splitlines()))
 if len(rows)!=1 or rows[0][0].strip()!='0' or rows[0][1].strip()!='NVIDIA RTX PRO 6000 Blackwell Workstation Edition':raise RuntimeError('Expected PRO6000 GPU0 required')
 a=rows[0]
 p=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=probe_seconds(deadline),check=True,start_new_session=True)
 apps=[]
 for row in csv.reader(p.stdout.splitlines()):
  if row:apps.append(dict(pid=int(row[0]),bytes=int(row[1])*2**20,identity=identity(int(row[0]))))
 return dict(name=a[1].strip(),free_bytes=int(a[2])*2**20,used_bytes=int(a[3])*2**20,utilization=int(a[4]),applications=apps)
def admit_existing(apps):
 for app in apps:
  p=Path('/proc')/str(app['pid']);who=app['identity']
  if who is None or who['uid']!=os.getuid():raise RuntimeError('Existing GPU process identity unavailable')
  command=(p/'cmdline').read_bytes()
  cwd=os.readlink(p/'cwd')
  if b'metaclaw-videogen' not in command or not cwd.startswith('/home/baicheng/.local/share/metaclaw-videogen/') or app['bytes']>2**30:
   raise RuntimeError('Existing GPU workload differs from preserved idle videoGen')
def owned_members(who):
 rows=[x for x in process_roster() if x['group_id']==who['group_id']]
 if any(x['uid']!=who['uid'] or x['session_id']!=who['session_id'] or x['start_ticks']<who['start_ticks'] for x in rows):raise RuntimeError('Owned process-group identity mismatch')
 actual=identity(who['pid'])
 if actual is not None and actual['state']!='Z' and not same_identity(actual,who):raise RuntimeError('Owned leader PID reused')
 return rows
def kill_owned(child,who,seconds):
 if child is None:return dict(reaped=True,returncode=None)
 deadline=time.monotonic()+seconds
 if who is None:
  if child.poll() is not None:return dict(reaped=True,returncode=child.wait(),identity_capture_before_exit=False)
  raise RuntimeError('No captured child identity; use supervisor-bound independent cleanup')
 if owned_members(who):
  try:os.killpg(who['group_id'],signal.SIGTERM)
  except ProcessLookupError:pass
  grace=min(deadline,time.monotonic()+8)
  while time.monotonic()<grace and owned_members(who):
   child.poll();time.sleep(.05)
  if owned_members(who):
   try:os.killpg(who['group_id'],signal.SIGKILL)
   except ProcessLookupError:pass
 child.wait(timeout=max(.1,deadline-time.monotonic()))
 while time.monotonic()<deadline and owned_members(who):time.sleep(.05)
 if owned_members(who):raise RuntimeError('Owned descendant remains after direct-child reap')
 return dict(reaped=True,returncode=child.returncode)

def main():
 root=Path(sys.argv[1]).resolve(strict=True)
 if root.parent!=Path(REMOTE_PARENT) or not root.name.startswith(REMOTE_PREFIX):raise RuntimeError('Isolated owned run path required')
 signal.signal(signal.SIGHUP,signal.SIG_IGN)
 allocation=json.loads((root/'allocation.json').read_text())
 plan=validate_plan(allocation['inputs'],allocation['plan']);LIMITS=plan
 if (allocation.get('schema')!='metahz.rfic60-candidate-gpu-allocation/1' or allocation['remote_root']!=str(root) or allocation.get('execute') is not True or plan['memory_mode']!='device' or allocation.get('native_lineage_readback_passed') is not True):raise RuntimeError('Current exact candidate device-memory allocation and original DC/AC lineage required')
 issued=datetime.fromisoformat(allocation['issued_at']).timestamp()
 if not 0<=time.time()-issued<LIMITS['stage_seconds']:raise RuntimeError('Current staging deadline expired')
 start=time.monotonic();stage_left=issued+LIMITS['stage_seconds']-time.time();stage_deadline=start+stage_left
 child=None;who=None;failure=None;cleanup=None;peak_rss=0;peak_gpu=0;native_started=False;native_code=None;roster=None
 save(root,'supervisor-identity.json',dict(root=str(root),identity=identity(os.getpid()),SIGHUP_ignored=True,native_children_own_sessions=True))
 try:
  resources=dict(observed_at=now(),device=gpu(stage_deadline),host_available_bytes=mem_available(),disk_free_bytes=shutil.disk_usage(root).free)
  save(root,'fresh-resources.json',resources)
  device=resources['device'];admit_existing(device['applications']);baseline={a['pid']:a for a in device['applications']}
  if device['utilization']>5 or device['free_bytes']<LIMITS['device_bytes']+LIMITS['device_headroom_bytes']:raise RuntimeError('Fresh idle GPU capacity insufficient')
  if resources['host_available_bytes']<=LIMITS['host_bytes']+LIMITS['host_headroom_bytes']:raise RuntimeError('Fresh host availability must exceed48GiB cap plus4GiB')
  if resources['disk_free_bytes']<LIMITS['fresh_remote_disk_bytes']:raise RuntimeError('Fresh disk below actual complete-state allocation plus headroom')
  if not plan['analysis_only']:
   symbolic_plan=json.loads((root/'symbolic-plan.json').read_text())
   for name in ('device_bytes','host_bytes','device_headroom_bytes','memory_mode'):
    if symbolic_plan[name]!=plan[name]:raise ValueError('Symbolic and factor memory policy differ')
   symbolic=replay_candidate(root/'symbolic-native',allocation['inputs'],symbolic_plan)
   if symbolic!=allocation['symbolic_readback']:raise ValueError('Original native symbolic replay differs')
   admit_factor_record(symbolic,allocation['inputs'],plan)
  bound=admit_inputs(root/'original.apf',root/'mixed-local.bin',root/'generic-apf',allocation['inputs'],checkpoint=lambda:probe_seconds(stage_deadline))
  save(root,'input-admission.json',bound)
  input_bytes=bound['apf_bytes']+bound['sidecar_bytes']+bound['executable_bytes']
  env=os.environ.copy();env.pop('CUDA_VISIBLE_DEVICES',None)
  env.update(LD_LIBRARY_PATH=':'.join(LIBRARY_DIRS),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDSS_LOG_LEVEL='1')
  p=subprocess.run(['/usr/bin/ldd',str(root/'generic-apf')],capture_output=True,text=True,env=env,timeout=probe_seconds(stage_deadline,15),start_new_session=True)
  (root/'libraries.log').write_text(p.stdout+p.stderr)
  if p.returncode or 'not found' in p.stdout:raise RuntimeError('Native loader dependencies unresolved')
  found={}
  for line in p.stdout.splitlines():
   fields=line.split()
   if len(fields)>2 and fields[1]=='=>' and fields[0] in ('libcudss.so.0','libcudart.so.12'):
    if str(Path(fields[2]).parent) not in LIBRARY_DIRS:raise RuntimeError('Native library outside selected PRO6000 paths')
    found[fields[0]]=fields[2]
  if set(found)!=set(('libcudss.so.0','libcudart.so.12')):raise RuntimeError('Both exact native libraries required')
  save(root,'loader-readback.json',dict(linked=found,actual_driver_execution=False))
  if time.monotonic()>=stage_deadline or (root/'cancel.request').exists():raise RuntimeError('Stage expired or explicitly cancelled before native')
  current=gpu(stage_deadline);admit_existing(current['applications'])
  if {a['pid'] for a in current['applications']}!=set(baseline) or any(not same_identity(a['identity'],baseline[a['pid']]['identity']) for a in current['applications']):raise RuntimeError('GPU process roster changed before native')
  if current['free_bytes']<LIMITS['device_bytes']+LIMITS['device_headroom_bytes'] or mem_available()<=LIMITS['host_bytes']+LIMITS['host_headroom_bytes']:raise RuntimeError('Fresh memory changed before native')
  probe_seconds(stage_deadline)
  command=arguments(root,allocation['inputs'],plan);save(root,'native-intent.json',dict(issued_at=now(),command=command,limits=LIMITS,memory_mode=plan['memory_mode'],physical_qualification=False))
  native_start=time.monotonic();native_deadline=min(native_start+LIMITS['native_seconds'],stage_deadline+LIMITS['native_seconds'])
  with (root/'native.log').open('xb') as log:
   child=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   native_started=True;who=identity(child.pid)
   save(root,'owned-child-native.json',dict(identity=who,phase='native',command=command,already_reaped_return_code=child.poll()))
   last_gpu=0;last_bytes=0
   while child.poll() is None:
    if time.monotonic()>=native_deadline or (root/'cancel.request').exists():raise TimeoutError('Native wall deadline or cancellation')
    if who is None:raise RuntimeError('Native identity unavailable while process still running')
    members=owned_members(who);ids={r['pid'] for r in members}
    rss=0
    for pid in ids|{os.getpid()}:
     try:rss+=int((Path('/proc')/str(pid)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
     except FileNotFoundError:pass
    peak_rss=max(peak_rss,rss)
    if rss>LIMITS['host_bytes']:raise MemoryError('Complete owned process-group RSS cap')
    if time.monotonic()-last_bytes>=1:
     current_bytes=directory_bytes(root)
     if current_bytes>LIMITS['total_output_bytes']:raise MemoryError('Complete remote input/output or metadata cap')
     last_bytes=time.monotonic()
    if time.monotonic()-last_gpu>=2:
     observed=inspect_sample(root,child,who,baseline,members,native_deadline,
      sample_gpu=gpu,owned_members=owned_members,same_identity=same_identity,device_bytes=LIMITS['device_bytes'])
     peak_gpu=max(peak_gpu,observed['owned_bytes'])
     if observed['native_exit_code'] is not None:break
     last_gpu=time.monotonic()
    time.sleep(.1)
   native_code=child.wait()
  if native_code:raise RuntimeError('Native driver exited with code '+str(native_code))
  final_bytes=directory_bytes(root)
  if final_bytes>LIMITS['total_output_bytes']:raise MemoryError('Final remote output or metadata cap')
  roster=(replay_candidate(root/'native',allocation['inputs'],plan) if plan['analysis_only'] else raw_artifact_roster(root/'native',allocation['inputs']))
  if plan['analysis_only']:save(root,'analysis-readback.json',roster)
 except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
 finally:
  try:cleanup=kill_owned(child,who,LIMITS['cleanup_seconds']/2)
  except BaseException as exc:failure=failure or dict(type=type(exc).__name__,message=str(exc));cleanup=dict(reaped=False,error=type(exc).__name__)
  if time.monotonic()-start>stage_left+LIMITS['native_seconds']+LIMITS['cleanup_seconds']/2:
   failure=failure or dict(type='AggregateDeadline',message='Remote stage, native and cleanup allocation exceeded')
  result=dict(completed_at=now(),elapsed_seconds=time.monotonic()-start,native_process_dispatched=native_started,
   native_process_returncode=native_code,native_process_completed=native_started and native_code==0,
   status='native_process_completed' if failure is None else 'native_process_failed' if native_started else 'pre_native_failed',
   failure=failure,cleanup=cleanup,sampled_peak_owned_rss=peak_rss,sampled_peak_owned_gpu=peak_gpu,
   artifact_roster=roster,analysis_only=plan['analysis_only'],independent_native_event_and_SI_readback_required=True,physical_qualification=False)
  save(root,'envelope-result.json',result)
  try:print(json.dumps(result),flush=True)
  except (BrokenPipeError,OSError):pass
 return 0 if failure is None else 2

if __name__=='__main__':raise SystemExit(main())
