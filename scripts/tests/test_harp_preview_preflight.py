"""Retired Python preview compatibility: explicit refusal, no numerical fallback."""
import builtins
import importlib.util
import json,math,os
from pathlib import Path
import subprocess,sys
import pytest

REPO=Path(__file__).resolve().parents[2]
SCRIPT=REPO/'scripts/harp_preview_preflight.py'
spec=importlib.util.spec_from_file_location('harp_preview_preflight',SCRIPT)
preflight=importlib.util.module_from_spec(spec);spec.loader.exec_module(preflight)

@pytest.fixture
def payload(tmp_path):
    root=tmp_path/'payload';(root/'metaclaw_solvers').mkdir(parents=True)
    (root/'metaclaw_solvers/__init__.py').write_text('# inert namespace fixture, never imported\n')
    return root

def assert_retired(value):
    assert value['schema']=='metaclaw.harp-preview-preflight/2'
    assert value['status']=='retired'and value['code']=='HARP_PYTHON_SOLVER_RETIRED'
    assert value['probe_launched']is False and value['probe']is None and value['child_exit_code']is None
    for key in ('dispatch_attempted','ssh_connection_opened','native_solve_executed','rust_runtime_verified','scientific_qualified','interpreter_execution_verified'):
        assert value[key]is False
    assert any(r['stage']=='retired_route'and r['code']==value['code']for r in value['refusals'])

def test_selected_files_preserve_current_solver_retirement_and_pure_contracts():
    files=preflight.selected_runtime_files()
    assert len(files)==len(set(files))
    assert 'metaclaw_core/harp_contract.py'in files
    assert 'metaclaw_core/patch_eng_v2_contract.py'in files
    assert not any(p.startswith(('metaclaw_solvers/harp/','metaclaw_solvers/antenna_evaluation/'))for p in files)

def test_positive_compatibility_result_is_explicit_retirement_without_import_or_dispatch(payload,tmp_path,monkeypatch):
    before={p.relative_to(payload).as_posix():p.read_bytes()for p in payload.rglob('*')if p.is_file()}
    original=builtins.__import__
    def no_retired_import(name,*a,**k):
        assert not name.startswith(('metaclaw_solvers.harp','metaclaw_solvers.antenna_evaluation'))
        return original(name,*a,**k)
    monkeypatch.setattr(builtins,'__import__',no_retired_import)
    monkeypatch.setattr(subprocess,'Popen',lambda *a,**k:pytest.fail('Retirement must not spawn a child'))
    receipt=tmp_path/'receipt.json';value=preflight.run(sys.executable,payload,receipt,cwd=tmp_path)
    assert_retired(value);assert json.loads(receipt.read_text())==value
    assert before=={p.relative_to(payload).as_posix():p.read_bytes()for p in payload.rglob('*')if p.is_file()}
    assert receipt.stat().st_size<=preflight.MAX_RECEIPT_BYTES

def test_real_isolated_cli_records_retirement_not_installed_Rust_admission(payload,tmp_path):
    receipt=tmp_path/'cli.json'
    done=subprocess.run([sys.executable,'-I','-B',str(SCRIPT),'--python',sys.executable,'--package-root',str(payload),
        '--receipt',str(receipt),'--cwd',str(tmp_path)],cwd=tmp_path,capture_output=True,text=True,timeout=10)
    assert done.returncode==preflight.EXIT_FAILED==3,done.stdout+done.stderr
    summary=json.loads(done.stdout);assert summary['status']=='retired'and summary['code']==preflight.RETIREMENT_CODE
    assert summary['rust_runtime_verified']is False and summary['dispatch_attempted']is False
    assert_retired(json.loads(receipt.read_text()))

def test_retained_old_payload_or_fake_worker_cannot_obtain_a_pass(payload,tmp_path):
    old=payload/'metaclaw_solvers/harp/runtime_preview.py';old.parent.mkdir();old.write_text("raise AssertionError('archived module must never be imported')")
    (payload/'bin').mkdir();(payload/'bin/metaclaw-harp-worker.exe').write_bytes(b'MZinert fixture, not a native worker')
    value=preflight.run(sys.executable,payload,cwd=tmp_path);assert_retired(value)

def test_source_tree_root_and_explicit_refused_roots_remain_refused_without_launch(payload,tmp_path):
    value=preflight.run(sys.executable,REPO/'python',tmp_path/'source.json',cwd=tmp_path)
    assert_retired(value)
    assert any(r['stage']=='package_root'and 'source tree'in r['message']for r in value['refusals'])
    assert any(r['stage']=='package_root'and 'refused root'in r['message']for r in value['refusals'])
    value=preflight.run(sys.executable,payload,cwd=tmp_path,refuse_roots=[payload])
    assert any('refused root'in r['message']for r in value['refusals'])

def test_missing_identity_is_diagnostic_only_and_never_an_admission(tmp_path):
    root=tmp_path/'empty';root.mkdir();value=preflight.run(sys.executable,root,cwd=tmp_path)
    assert_retired(value);assert any('identity files'in r['message']for r in value['refusals'])

@pytest.mark.parametrize('timeout',[True,False,0,-1,float('nan'),float('inf'),-float('inf'),float('1e-999'),301,'10'])
def test_malformed_nonfinite_underflow_or_unbounded_timeout_refuses(payload,tmp_path,timeout):
    receipt=tmp_path/'bad.json'
    with pytest.raises(ValueError,match='Timeout'):preflight.run(sys.executable,payload,receipt,cwd=tmp_path,timeout_s=timeout)
    assert not receipt.exists()

def test_receipt_is_create_only_outside_payload_and_not_link_aliased(payload,tmp_path):
    existing=tmp_path/'existing.json';existing.write_text('{}')
    with pytest.raises(FileExistsError):preflight.run(sys.executable,payload,existing)
    with pytest.raises(ValueError,match='under the package root'):preflight.run(sys.executable,payload,payload/'receipt.json')
    with pytest.raises(ValueError,match='working directory'):preflight.run(sys.executable,payload,tmp_path/'cwd.json',cwd=payload)
    assert not(tmp_path/'cwd.json').exists()
    alias=tmp_path/'alias'
    if os.name=='nt':
        subprocess.run(['cmd.exe','/d','/c','mklink','/J',str(alias),str(payload)],capture_output=True,check=True,timeout=5)
    else:os.symlink(payload,alias,target_is_directory=True)
    with pytest.raises(ValueError,match='Linked path'):preflight.run(sys.executable,alias,cwd=tmp_path)
    with pytest.raises(ValueError,match='Linked path'):preflight.run(sys.executable,payload,alias/'receipt.json',cwd=tmp_path)
    assert not(payload/'receipt.json').exists()

def test_bounded_receipt_refuses_before_creating_a_partial_record(payload,tmp_path,monkeypatch):
    monkeypatch.setattr(preflight,'MAX_RECEIPT_BYTES',32)
    receipt=tmp_path/'oversized.json'
    with pytest.raises(ValueError,match='fixed byte bound'):preflight.run(sys.executable,payload,receipt,cwd=tmp_path)
    assert not receipt.exists()

def test_malformed_path_and_refused_roster_are_rejected(payload,tmp_path):
    for change in (dict(python=tmp_path/'missing-python'),dict(cwd=tmp_path/'missing-cwd'),dict(refuse_roots='arbitrary'),dict(refuse_roots=[tmp_path]*65)):
        args=dict(python=sys.executable,package_root=payload,cwd=tmp_path);args.update(change)
        with pytest.raises((ValueError,OSError)):preflight.run(**args)

def test_invalid_CLI_input_keeps_exit2_and_creates_no_receipt(payload,tmp_path):
    receipt=tmp_path/'invalid-cli.json'
    done=subprocess.run([sys.executable,'-I','-B',str(SCRIPT),'--package-root',str(payload),'--receipt',str(receipt),
        '--timeout-s','nan'],capture_output=True,text=True,timeout=10)
    assert done.returncode==preflight.EXIT_INVALID==2
    assert json.loads(done.stdout)['status']=='invalid'and not receipt.exists()
