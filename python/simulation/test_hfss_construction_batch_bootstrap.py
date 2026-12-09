"""Inert/fake runtime fixtures; subprocess checks never launch or license AEDT."""
import ast
from copy import deepcopy
from metaclaw_hfss.runtime import native_protocol as data_protocol
import os
from pathlib import Path
import subprocess
import sys
import pytest

from simulation.adapters.hfss_construction import batch_bootstrap as boot

IDENTITY={'pid':42,'creation_time_ns':1000000,'executable':'C:/runtime/python.exe'}
NONCE='c'*64


def fixture(tmp_path, *, preamble=False):
    root=tmp_path/'case';runtime=root/'runtime';(runtime/'hfss').mkdir(parents=True)
    (runtime/'helper.py').write_text('VALUE=17\n',encoding='utf-8')
    source=(boot.render_preamble('worker')+'\nfrom helper import VALUE\nassert VALUE == 17\n(run/"body-ran.txt").write_text("fake-only")\n'
            if preamble else '# inert worker\n')
    (runtime/'hfss/runner.py').write_text(source,encoding='utf-8')
    (runtime/'run_supervisor.py').write_text('# inert supervisor\n',encoding='utf-8')
    manifest={'schema':'metaclaw.hfss_bound_input_manifest/3.0','encoding':data_protocol.ENCODING,'entrypoint':'hfss/runner.py','import_root':'hfss',
        'files':{p.relative_to(runtime).as_posix():boot._sha(p) for p in sorted(runtime.rglob('*')) if p.is_file()}}
    path=runtime/'input-manifest.yaml';path.write_text(data_protocol.dumps(manifest),encoding='utf-8')
    return root,manifest,boot._sha(path)


def verify(root,digest,records):
    return boot.verify_runtime(root,expected_manifest_sha256=digest,nonce=NONCE,role='worker',identity=IDENTITY,
                               progress=lambda r:(records.append(r) or True))


def test_complete_snapshot_reports_each_verified_file_and_exact_manifest(tmp_path):
    root,manifest,digest=fixture(tmp_path);records=[]
    result=verify(root,digest,records)
    assert result['accepted'] is True and result['native_launched'] is False
    assert result['manifest']==manifest and result['verified_files']==manifest['files']
    assert [r['member'] for r in records]==list(manifest['files'])
    assert [r['completed'] for r in records]==list(range(1,len(records)+1))


@pytest.mark.parametrize('mutation',['wrong_hash','extra_file','changed_file','unsafe_member','wrong_contract','duplicate_json_key'])
def test_unbound_runtime_and_manifest_fail_before_acceptance(tmp_path,mutation):
    root,manifest,digest=fixture(tmp_path);runtime=root/'runtime';path=runtime/'input-manifest.yaml'
    if mutation=='wrong_hash':digest='f'*64
    elif mutation=='extra_file':(runtime/'extra.py').write_text('unbound')
    elif mutation=='changed_file':(runtime/'helper.py').write_text('changed')
    elif mutation=='unsafe_member':
        manifest['files']['../escape.py']=manifest['files'].pop('helper.py');path.write_text(data_protocol.dumps(manifest));digest=boot._sha(path)
    elif mutation=='wrong_contract':
        manifest['import_root']='another';path.write_text(data_protocol.dumps(manifest));digest=boot._sha(path)
    else:
        path.write_text('{"schema":"one","schema":"two"}');digest=boot._sha(path)
    with pytest.raises(ValueError):verify(root,digest,[])


def test_unacknowledged_progress_stops_bootstrap(tmp_path):
    root,_,digest=fixture(tmp_path)
    with pytest.raises(RuntimeError,match='not acknowledged'):
        boot.verify_runtime(root,expected_manifest_sha256=digest,nonce=NONCE,role='worker',
                            identity=IDENTITY,progress=lambda _:None)


def test_process_nonce_and_member_bound_progress_only_advances_once(tmp_path):
    root,manifest,digest=fixture(tmp_path);records=[];verify(root,digest,records)
    binding={'run_id':root.name,'role':'worker','manifest_sha256':digest,'nonce':NONCE,'pid':42}
    args=dict(binding=binding,members=list(manifest['files']),assert_process=lambda i:i==IDENTITY)
    assert boot.progress_advanced(records[0],**args) is True
    assert boot.progress_advanced(records[0],previous=records[0],**args) is False
    assert boot.progress_advanced(records[-1],previous=records[0],**args) is True
    with pytest.raises(ValueError,match='regressed'):
        boot.progress_advanced(records[0],previous=records[-1],**args)


@pytest.mark.parametrize('field,value',[('nonce','d'*64),('role','supervisor'),('manifest_sha256','d'*64),
    ('completed',True),('total',500),('member','unbound.py'),('native_launched',0),('content_verified',1)])
def test_corrupt_or_foreign_progress_cannot_reset_stall_timer(tmp_path,field,value):
    root,manifest,digest=fixture(tmp_path);records=[];verify(root,digest,records)
    record=deepcopy(records[0]);record[field]=value
    binding={'run_id':root.name,'role':'worker','manifest_sha256':digest,'nonce':NONCE,'pid':42}
    with pytest.raises((ValueError,RuntimeError)):
        boot.progress_advanced(record,binding=binding,members=list(manifest['files']),assert_process=lambda i:i==IDENTITY)


def test_reused_pid_cannot_reset_stall_timer(tmp_path):
    root,manifest,digest=fixture(tmp_path);records=[];verify(root,digest,records)
    binding={'run_id':root.name,'role':'worker','manifest_sha256':digest,'nonce':NONCE,'pid':42}
    with pytest.raises(RuntimeError,match='exact owned child'):
        boot.progress_advanced(records[0],binding=binding,members=list(manifest['files']),assert_process=lambda _:False)


def test_terminal_receipt_is_create_only_while_progress_can_replace(tmp_path):
    path=tmp_path/'receipt.yaml'
    boot.publish_yaml(path,{'first':True})
    with pytest.raises(FileExistsError):boot.publish_yaml(path,{'second':True})
    assert data_protocol.loads(path.read_text())=={'first':True}
    boot.publish_yaml(path,{'second':True},replace=True)
    assert data_protocol.loads(path.read_text())=={'second':True} and not list(tmp_path.glob('*.writing'))


def test_progress_publication_retries_transient_windows_reader_contention(tmp_path,monkeypatch):
    path=tmp_path/'progress.yaml';boot.publish_yaml(path,{'completed':1})
    original=boot.os.replace;calls=[]
    def replace(source,target):
        calls.append(True)
        if len(calls)<3:
            assert data_protocol.loads(path.read_text())=={'completed':1}
            raise PermissionError('brief reader handle')
        return original(source,target)
    monkeypatch.setattr(boot.os,'replace',replace)
    boot.publish_yaml(path,{'completed':2},replace=True)
    assert len(calls)==3 and data_protocol.loads(path.read_text())=={'completed':2}


def test_exhausted_progress_replace_preserves_previous_receipt(tmp_path,monkeypatch):
    path=tmp_path/'progress.yaml';boot.publish_yaml(path,{'completed':1})
    def denied(*_):raise PermissionError('persistent denial')
    monkeypatch.setattr(boot.os,'replace',denied)
    with pytest.raises(PermissionError):boot.publish_yaml(path,{'completed':2},replace=True,replace_timeout=0)
    assert data_protocol.loads(path.read_text())=={'completed':1} and not list(tmp_path.glob('*.writing'))


@pytest.mark.skipif(os.name!='nt',reason='Production standalone preamble is pinned to Windows')
@pytest.mark.parametrize('tampered',[False,True])
def test_standalone_preamble_imports_local_body_only_after_verification(tmp_path,tampered):
    root,_,digest=fixture(tmp_path,preamble=True)
    if tampered:(root/'runtime/helper.py').write_text('VALUE=99\n')
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1'};env.pop('PYTHONPATH',None)
    result=subprocess.run([sys.executable,str(root/'runtime/hfss/runner.py'),str(root),
        '--manifest-sha256',digest,'--nonce',NONCE,'--preflight-only'],cwd=root,env=env,
        capture_output=True,text=True,timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
    assert (result.returncode==0) is (not tampered), result.stderr
    assert (root/'body-ran.txt').exists() is (not tampered)
    if not tampered:
        report=data_protocol.loads((root/'worker-bootstrap.yaml').read_text())
        assert report['accepted'] is True and report['identity']['pid']!=os.getpid()
        assert report['identity']['creation_time_ns']>0 and report['native_launched'] is False


def test_bootstrap_module_imports_only_standard_library_and_has_no_native_body():
    tree=ast.parse(boot.render_preamble("worker"))
    imports={n.names[0].name.split('.')[0] for n in tree.body if isinstance(n,ast.Import)}
    imports|={n.module.split('.')[0] for n in tree.body if isinstance(n,ast.ImportFrom) and n.module}
    assert imports<={'ctypes','hashlib','json','os','pathlib','re','stat','sys','time','uuid','types','argparse'}
    assert 'Desktop(' not in boot.render_preamble('worker')


@pytest.mark.skipif(os.name!='nt',reason='Production supervised preflight requires Windows')
@pytest.mark.parametrize('unexpected_child',[False,True])
def test_real_supervised_inert_worker_has_no_console_child_and_rejects_other_children(tmp_path,monkeypatch,unexpected_child):
    from simulation.adapters.hfss_construction import supervisor as sup, batch_worker as worker, floquet_batch
    root,manifest,_=fixture(tmp_path)
    runtime=root/'runtime';runner=runtime/'hfss/runner.py'
    body='''
import time
publish_yaml(run/'preflight-report.yaml',{
    'status':'preflight_verified','input_manifest_sha256':bootstrap_args.manifest_sha256,
    'runner_sha256':runtime_verified['manifest']['files']['hfss/runner.py'],
    'project_count':1,'native_launched':False,'license_probed':False,'release':None,
    'native_ports_observed':False,'training_admitted':False})
'''
    if unexpected_child:
        body+='''
import subprocess
child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(10)'],creationflags=subprocess.DETACHED_PROCESS)
time.sleep(10)
'''
    else:body+='time.sleep(1)\n'
    runner.write_text(boot.render_preamble('worker')+body,encoding='utf-8')
    manifest.update(preflight_only_snapshot=True,purpose=floquet_batch.PURPOSE)
    manifest['files']['hfss/runner.py']=boot._sha(runner)
    path=runtime/'input-manifest.yaml';path.write_text(data_protocol.dumps(manifest),encoding='utf-8')
    digest=boot._sha(path)
    config={'root':root,'runtime':runtime,'manifest':manifest,'manifest_path':path,
        'entrypoint':runner,'entrypoint_sha256':boot._sha(runner),'jobs':[{}]}
    monkeypatch.setattr(sup,'validate_inputs',lambda _:config)
    monkeypatch.setattr(worker,'verify_module_bindings',lambda _:None)
    monkeypatch.setattr(floquet_batch,'progress_members',lambda _:[])
    result=sup.run_preflight(root,expected_manifest_sha256=digest,nonce=NONCE)
    if unexpected_child:
        assert result['reason']=='unexpected_descendant_during_filesystem_preflight'
        assert result['observed_descendants'] and result['cleanup']
    else:
        assert result['reason'] is None and result['returncode']==0
        assert result['observed_descendants']==[] and result['native_launched'] is False
