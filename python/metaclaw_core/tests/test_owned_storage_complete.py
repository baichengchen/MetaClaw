from pathlib import Path
import importlib.util,os,subprocess,time
import pytest

@pytest.fixture
def m():
 from metaclaw_core import owned_storage
 return owned_storage

def setup(tmp_path):
 root=tmp_path/'case';root.mkdir();(root/'data').write_bytes(b'12345');return root

def scan(m,root,rows,**kwargs):
 return m.scan_owned_storage_complete(root,root/'exports',m.StorageLimits(case_bytes=1000,case_files=100,export_bytes=500),policy=m.CompleteScanPolicy(**kwargs),record_attempt=rows.append)

def test_full_fresh_counts_no_cache(m,tmp_path):
 root=setup(tmp_path);rows=[];v=scan(m,root,rows)
 assert v['complete']and v['sample']['files']==1 and v['sample']['bytes']==5 and not v['cached_counters_used']
 assert len(rows)==1 and rows[0]['kind']=='fresh_complete'

def test_existing_raw_real_directory_rename_reproduces_unlabelled_absence(m,tmp_path,monkeypatch):
 root=setup(tmp_path);victim=root/'live';victim.mkdir();original=m.canonical_path;once=[True]
 def canonical(p,**kwargs):
  if p==victim and once[0]:once[0]=False;victim.rename(root/'renamed')
  return original(p,**kwargs)
 monkeypatch.setattr(m,'canonical_path',canonical)
 with pytest.raises(m.StorageViolation)as error:
  m.scan_owned_storage(root,root/'exports',m.StorageLimits())
 assert str(error.value)=='Owned storage: path is absent'
 assert error.value.sample['complete'] is False
 assert 'current_directory' not in error.value.sample

@pytest.mark.parametrize('operation',['file_rename','directory_rename','directory_delete_recreate'])
def test_real_windows_atomic_windows_require_new_whole_scan(m,tmp_path,monkeypatch,operation):
 root=setup(tmp_path);victim=root/'live';rows=[];once=[True]
 if operation=='file_rename':
  victim.write_bytes(b'payload');original=Path.lstat
  def lstat(p,*a,**k):
   if p==victim and once[0]:once[0]=False;victim.rename(root/'renamed')
   return original(p,*a,**k)
  monkeypatch.setattr(Path,'lstat',lstat)
 else:
  victim.mkdir();original=m.canonical_path
  def canonical(p,**k):
   if p==victim and once[0]:
    once[0]=False
    if operation=='directory_rename':victim.rename(root/'renamed')
    else:victim.rmdir()
   return original(p,**k)
  monkeypatch.setattr(m,'canonical_path',canonical)
 def record(row):
  rows.append(row)
  if operation=='directory_delete_recreate'and len(rows)==1:victim.mkdir();(victim/'new').write_bytes(b'new payload')
 v=m.scan_owned_storage_complete(root,root/'exports',m.StorageLimits(case_bytes=1000,case_files=100,export_bytes=500),policy=m.CompleteScanPolicy(),record_attempt=record)
 assert len(rows)==2 and rows[0]['sample']['complete']is False and rows[1]['sample']['complete']is True
 assert v['sample']['files']==(2 if operation!='directory_rename' else 1)
 assert all(row['attempt']==i+1 for i,row in enumerate(rows))

def test_continuous_directory_churn_is_bounded_and_recorded(m,tmp_path,monkeypatch):
 root=setup(tmp_path);(root/'live').mkdir();rows=[];original=m.canonical_path;count=[0]
 def canonical(p,**k):
  if p!=root and p.is_dir():count[0]+=1;p.rename(root/('moved'+str(count[0])))
  return original(p,**k)
 monkeypatch.setattr(m,'canonical_path',canonical)
 with pytest.raises(m.StorageViolation)as error:scan(m,root,rows)
 assert len(rows)==3 and len(error.value.sample['attempts'])==3
 assert all(x['sample']['complete']is False for x in rows)

def test_persistent_missing_root_is_fatal_not_retried(m,tmp_path):
 rows=[]
 with pytest.raises(m.StorageViolation):scan(m,tmp_path/'absent',rows)
 assert len(rows)==1 and rows[0]['kind']=='fatal'

@pytest.mark.parametrize('fault',['export_same','quota','hardlink','junction','unknown_IO'])
def test_nontransient_failures_never_become_retry_authority(m,tmp_path,monkeypatch,fault):
 root=setup(tmp_path);rows=[];limits=m.StorageLimits(case_bytes=1000,case_files=100,export_bytes=500);export=root/'exports'
 if fault=='export_same':export=root
 elif fault=='quota':limits=m.StorageLimits(case_bytes=1,case_files=100,export_bytes=1)
 elif fault=='hardlink':os.link(root/'data',root/'alias')
 elif fault=='junction':
  outside=tmp_path/'foreign';outside.mkdir();(outside/'payload').write_bytes(b'foreign')
  result=subprocess.run(['cmd.exe','/c','mklink','/J',str(root/'alias'),str(outside)],capture_output=True,timeout=5)
  assert result.returncode==0,result.stderr
 else:monkeypatch.setattr(m,'_scan_owned_storage_attempt',lambda *a,**kwargs:(_ for _ in()).throw(PermissionError('unknown native IO')))
 with pytest.raises(m.StorageViolation):m.scan_owned_storage_complete(root,export,limits,policy=m.CompleteScanPolicy(),record_attempt=rows.append)
 assert len(rows)==1 and rows[0]['kind']=='fatal'

def test_root_replacement_after_scan_refuses(m,tmp_path):
 root=setup(tmp_path);rows=[]
 def record(row):rows.append(row);root.rename(tmp_path/'old-root');root.mkdir()
 with pytest.raises(m.StorageViolation,match='Root binding'):m.scan_owned_storage_complete(root,root/'exports',m.StorageLimits(),policy=m.CompleteScanPolicy(),record_attempt=record)
 assert len(rows)==1

def test_existing_export_root_replacement_refuses(m,tmp_path):
 root=setup(tmp_path);export=root/'exports';export.mkdir();rows=[]
 def record(row):rows.append(row);export.rename(root/'old-export');export.mkdir()
 with pytest.raises(m.StorageViolation,match='Root binding'):m.scan_owned_storage_complete(root,export,m.StorageLimits(),policy=m.CompleteScanPolicy(),record_attempt=record)
 assert len(rows)==1

def test_recorder_failure_retains_attempt_and_never_retries(m,tmp_path):
 root=setup(tmp_path);rows=[]
 def record(row):rows.append(row);raise OSError('attempt journal refused')
 with pytest.raises(m.StorageViolation,match='recording refused')as error:m.scan_owned_storage_complete(root,root/'exports',m.StorageLimits(),policy=m.CompleteScanPolicy(),record_attempt=record)
 assert len(rows)==1 and error.value.sample['recording_failed']is True
 assert len(error.value.sample['attempts'])==1 and error.value.sample['complete']is False

@pytest.mark.parametrize('late',['scan','record'])
def test_complete_but_late_scan_or_record_refuses(m,tmp_path,monkeypatch,late):
 root=setup(tmp_path);rows=[]
 if late=='scan':
  original=m._scan_owned_storage_attempt
  def delayed(*args,**kwargs):time.sleep(.6);return original(*args,**kwargs)
  monkeypatch.setattr(m,'_scan_owned_storage_attempt',delayed)
 def record(row):
  rows.append(row)
  if late=='record':time.sleep(.6)
 with pytest.raises(m.StorageViolation,match='deadline'):m.scan_owned_storage_complete(root,root/'exports',m.StorageLimits(),policy=m.CompleteScanPolicy(),record_attempt=record)
 assert len(rows)==1 and rows[0]['sample']['complete']is True

@pytest.mark.parametrize('kwargs',[{'max_attempts':True},{'max_attempts':2},{'max_attempts':4},{'max_seconds':.1},{'max_seconds':float('nan')},{'max_seconds':0}])
def test_fixed_policy_refuses_invalid_bounds(m,kwargs):
 with pytest.raises(ValueError):m.CompleteScanPolicy(**kwargs)
