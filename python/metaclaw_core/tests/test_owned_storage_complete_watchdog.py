"""Actual inert workers exercise the opt-in C/client/full-journal boundary."""
import json,os,sys,time
from pathlib import Path
import pytest
from metaclaw_core import owned_storage as core

def limits():return core.StorageLimits(case_bytes=2<<20,case_files=200,export_bytes=1<<20,poll_seconds=.02)
def binding():return dict(run_id='complete-watchdog-source-test',source_request={'fixture':'inert'},policy={'fixed':'source-test'})

def child(root,export):
 return '\n'.join([
  'import os,sys,json,time',f'sys.path.insert(0,{str(Path("python").resolve())!r})',
  'from pathlib import Path','from metaclaw_core import owned_storage as c',
  f'root=Path({str(root)!r});export=Path({str(export)!r})',f'binding={binding()!r}',
  'limits=c.StorageLimits(case_bytes=2<<20,case_files=200,export_bytes=1<<20,poll_seconds=.02)',
  'for i,phase in enumerate(["before-license","before-analyze","after-analyze"]):',
  ' proof=c.validate_storage_watchdog(os.environ[c.ENVIRONMENT],case_root=root,export_root=export,binding=binding,limits=limits,phase=phase,complete_scan_policy=c.CompleteScanPolicy())',
  ' (export/(str(i)+".json")).write_text(json.dumps(proof));time.sleep(.03)',
 ])

def test_real_client_fresh_challenges_after_actual_atomic_retry(monkeypatch,tmp_path):
 root=tmp_path/'case';root.mkdir();export=root/'exports';export.mkdir();victim=root/'live';victim.mkdir()
 original=core.canonical_path;once=[True]
 def rename(path,**kwargs):
  if path==victim and once[0]:once[0]=False;victim.rename(root/'renamed')
  return original(path,**kwargs)
 monkeypatch.setattr(core,'canonical_path',rename)
 value=core.run_guarded([sys.executable,'-I','-B','-S','-c',child(root,export)],case_root=root,export_root=export,
  binding=binding(),limits=limits(),receipt_path=tmp_path/'terminal.json',timeout_seconds=10,max_memory_bytes=256<<20,complete_scan_policy=core.CompleteScanPolicy())
 assert value['accepted'] and value['all_samples_complete'] and value['all_raw_attempts_complete']is False
 assert value['raw_scan_attempts']==value['journalled_raw_scan_attempts']
 rows=[json.loads(x)for x in Path(value['sample_journal']).read_text().splitlines()]
 assert any(x['kind']=='scan_attempt'and x['attempt']['sample']['complete']is False for x in rows)
 assert rows[-1]['kind']=='terminal'and value['final_sample']['complete']is True
 assert 'complete_scan'not in value['final_sample']
 for i in range(3):
  proof=json.loads((export/(str(i)+'.json')).read_text())
  assert proof['sample']['complete']is True and proof['sample']['started_ns']>=proof['request_observed_ns']
  assert proof['complete_scan_policy']==core.complete_scan_policy_record(core.CompleteScanPolicy())

def test_actual_original_job_stops_on_continuous_churn(monkeypatch,tmp_path):
 root=tmp_path/'case';root.mkdir();export=root/'exports';export.mkdir();(root/'live0').mkdir();control=root/'control';control.mkdir();count=[0]
 original=core.canonical_path
 def rename(path,**kwargs):
  if path.name.startswith('live')and path.is_dir():count[0]+=1;path.rename(root/('live'+str(count[0])))
  return original(path,**kwargs)
 monkeypatch.setattr(core,'canonical_path',rename)
 marker=root/'would-have-entered-native'
 owner=core.WindowsOwnedProcess([sys.executable,'-I','-B','-S','-c',f'import time;from pathlib import Path;time.sleep(2);Path({str(marker)!r}).write_text("unsafe");time.sleep(20)'])
 watcher=core.OwnedStorageWatchdog(owner,case_root=root,export_root=export,binding=binding(),limits=limits(),control_root=control,receipt_path=tmp_path/'terminal.json',complete_scan_policy=core.CompleteScanPolicy()).start()
 try:
  end=time.monotonic()+5
  while owner.poll()is None and time.monotonic()<end:time.sleep(.01)
  assert owner.poll()is not None
  result=watcher.finish();assert not result['accepted']and result['original_job_terminated']
  assert len(watcher.scan_attempts)==3 and not marker.exists()
 finally:owner.terminate();owner.wait(timeout=5);owner.close()

def test_strict_final_raw_scan_does_not_retry_after_journal_close(monkeypatch,tmp_path):
 root=tmp_path/'case';root.mkdir();export=root/'exports';export.mkdir();control=root/'control';control.mkdir()
 owner=core.WindowsOwnedProcess([sys.executable,'-I','-B','-S','-c','import time;time.sleep(.3)'])
 watcher=core.OwnedStorageWatchdog(owner,case_root=root,export_root=export,binding=binding(),limits=limits(),control_root=control,receipt_path=tmp_path/'terminal.json',complete_scan_policy=core.CompleteScanPolicy())
 original=core.scan_owned_storage;calls=[]
 def final(*args):
  assert watcher._journal.closed;calls.append(True)
  return dict(complete=False,error='source-test final incomplete')
 monkeypatch.setattr(core,'scan_owned_storage',final)
 watcher.start()
 try:
  owner.wait(timeout=5);result=watcher.finish()
  assert not result['accepted']and calls==[True]and result['final_sample']['complete']is False
 finally:owner.terminate();owner.wait(timeout=5);owner.close()

def test_cancelled_complete_scan_cannot_record_or_admit(tmp_path):
 root=tmp_path/'case';root.mkdir();rows=[];cancel=[False]
 def active():core.require(not cancel[0],'source-test cancelled')
 def record(row):rows.append(row);cancel[0]=True
 with pytest.raises(ValueError,match='cancelled'):
  core.scan_owned_storage_complete(root,root/'exports',limits(),policy=core.CompleteScanPolicy(),record_attempt=record,active_check=active)
 assert len(rows)==1
