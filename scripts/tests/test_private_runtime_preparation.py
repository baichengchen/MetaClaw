"""Small real-package and path-safety tests; no native solver or installation."""
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest


def module(name):
    p=Path(__file__).parents[1]/(name+'.py')
    spec=importlib.util.spec_from_file_location(name,p)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


workbench=module('prepare_private_workbench')


@pytest.fixture
def export(tmp_path):
    source=tmp_path/'static'
    files={'antenna.html':b'<script src="/_next/chunk.js"></script>', 'antenna.txt':b'RSC',
           'favicon.svg':b'<svg/>','frontend-release.yaml':b'version: fixture\n',
           'models/rayban_meta.glb':b'fixture', '_next/chunk.js':b'// workbench',
           'dashboard/static/theme.css':b'body{}'}
    for name,data in files.items():
        p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    return source,files


def test_bundle_preserves_bytes_and_manifest(export,tmp_path):
    source,files=export
    result=workbench.prepare(source,tmp_path/'bundle','private-fixture')
    with zipfile.ZipFile(result['archive']) as z:
        for name,data in files.items():assert z.read(name)==data
        m=json.loads(z.read('manifest.json'))
        assert m['package_id']=='private-fixture'
        assert len(m['files'])==len(files)


def test_missing_literal_resource_refused(export,tmp_path):
    source,_=export;(source/'_next/chunk.js').unlink()
    with pytest.raises(ValueError,match='Missing referenced'):workbench.prepare(source,tmp_path/'bad','private-fixture')
    assert not (tmp_path/'bad').exists()


def test_private_capture_never_overwrites_or_writes_under_input(export,tmp_path):
    source,_=export
    with pytest.raises(ValueError,match='overlaps'):workbench.prepare(source,source/'output','private-fixture')
    output=tmp_path/'existing';output.mkdir()
    with pytest.raises(FileExistsError):workbench.prepare(source,output,'private-fixture')


RETIRED_PREVIEW_COMMANDS={
    'build_harp_preview_wheel':['--source','frozen','--output','wheel','--package-id','fixture','--overlay','runtime_preview.py','--prepare-only'],
    'install_harp_preview_remote':['--wheel-build','build.json','--package-id','fixture','--slot','/home/user/metaclaw_private_runtimes/fixture',
        '--dependency-python','/home/user/retained/bin/python','--dependency-site-packages','/home/user/retained/lib/python3.11/site-packages',
        '--receipt','plan.json','--execute'],
}


@pytest.mark.parametrize('name',sorted(RETIRED_PREVIEW_COMMANDS))
def test_retired_harp_preview_command_refuses_its_old_invocation(name,tmp_path):
    """HARP-033: the Python preview packaging route has no pass path and no side effect."""
    import subprocess
    import sys
    script=Path(__file__).parents[1]/(name+'.py')
    result=subprocess.run([sys.executable,'-I','-B',str(script),*RETIRED_PREVIEW_COMMANDS[name]],
        capture_output=True,text=True,encoding='utf-8',timeout=15,cwd=tmp_path)
    assert result.returncode==3,result.stderr
    record=json.loads(result.stdout)
    assert record['status']=='retired' and record['code']=='HARP_PYTHON_SOLVER_RETIRED'
    assert list(tmp_path.iterdir())==[]


@pytest.mark.parametrize('name',sorted(RETIRED_PREVIEW_COMMANDS))
def test_retired_harp_preview_command_names_no_archived_solver_module(name):
    source=(Path(__file__).parents[1]/(name+'.py')).read_text(encoding='utf-8')
    for archived in ('metaclaw_solvers','antenna_evaluation','runtime_preview','paramiko','subprocess'):
        assert archived not in source
    assert module(name).retired()['status']=='retired'
