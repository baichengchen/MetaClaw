"""No native launch: bound workspaces and source/port batch validation."""
import ast
import copy
import hashlib
from metaclaw_hfss.runtime import native_protocol as protocol
from pathlib import Path
import pytest

from simulation.adapters.hfss_construction import floquet_batch as b, floquet_observer as o


def fixture(tmp_path):
    runtime=tmp_path/'runtime';runtime.mkdir()
    source={'excitations':[{'id':'top','kind':'floquet_port','waveform':{'modes':2,'renormalize':True}}]}
    source_path=runtime/'simir.yaml';source_path.write_text(protocol.dumps(source))
    plan=o.plan_project(source,source_identity='a'*64,design_name='Model',native_port_names={'top':'Floquet1'})
    data=b'synthetic-only AEDT bytes';digest=hashlib.sha256(data).hexdigest()
    for parent in (runtime/'checkpoints/0000',tmp_path/'active-projects/0000'):
        parent.mkdir(parents=True);(parent/'model.aedt').write_bytes(data)
    descriptor={'schema':b.SCHEMA,'encoding':b.data_protocol.ENCODING,'purpose':b.PURPOSE,'projects':[{'source_identity':'a'*64,
        'plan':plan,'checkpoint_relative':'checkpoints/0000/model.aedt','active_relative':'active-projects/0000/model.aedt',
        'project_sha256':digest,'payload':[{'relative_path':'model.aedt','sha256':digest,'size':len(data)}]}]}
    path=runtime/'floquet-observation.yaml';path.write_text(protocol.dumps(descriptor))
    config={'root':tmp_path,'runtime':runtime,'paths':{'floquet-observation.yaml':path,'simir.yaml':source_path},
        'jobs':[{'source_identity':'a'*64,'input':'simir.yaml'}],
        'manifest':{'files':{'checkpoints/0000/model.aedt':digest}}}
    return config,descriptor


def test_batch_binds_every_project_source_plan_and_complete_companion_workspace(tmp_path):
    config,descriptor=fixture(tmp_path)
    assert b.validate_batch(config)==descriptor


def test_workspace_progress_distinguishes_both_copies_from_complete_project_plan(tmp_path):
    config,descriptor=fixture(tmp_path);records=[]
    assert b.validate_batch(config,progress=lambda r:(records.append(r) or True))==descriptor
    assert [r['stage'] for r in records]==['project_payload','project_payload','project_plans']
    assert records[0]['scope']!=records[1]['scope']
    assert all(r['content_verified'] is True and r['native_launched'] is False for r in records)
    planned=b.progress_members(config)
    assert [protocol.loads(value) for value in planned[-3:]]==records


def test_bad_active_copy_preserves_only_verified_checkpoint_progress(tmp_path):
    config,_=fixture(tmp_path);records=[]
    (tmp_path/'active-projects/0000/model.aedt').write_text('changed')
    with pytest.raises(ValueError,match='payload bytes differ'):
        b.validate_batch(config,progress=lambda r:(records.append(r) or True))
    assert len(records)==1 and records[0]['stage']=='project_payload'
    assert 'checkpoints' in records[0]['scope']


def test_progress_retention_failure_cannot_be_counted_as_a_verified_project(tmp_path):
    from simulation.adapters.hfss_construction.batch_worker import EvidenceWriteError
    config,_=fixture(tmp_path)
    with pytest.raises(EvidenceWriteError,match='not acknowledged'):
        b.validate_batch(config,progress=lambda _:False)


def test_explicit_preflight_returns_before_license_runtime_or_native_admission(tmp_path,monkeypatch):
    config,_=fixture(tmp_path);config['manifest_path']=config['paths']['floquet-observation.yaml']
    config['entrypoint_sha256']='f'*64;records=[]
    monkeypatch.setattr(b,'validate_inputs',lambda root,progress:config)
    monkeypatch.setattr(b,'verify_module_bindings',lambda _:None)
    def forbidden(*args,**kwargs):raise AssertionError('Preflight reached native dependency admission')
    monkeypatch.setattr(b.importlib.metadata,'version',forbidden)
    result=b.run(tmp_path,preflight_only=True,preflight_progress=lambda r:(records.append(r) or True))
    assert result['status']=='preflight_verified' and result['project_count']==result['port_count']==1
    assert result['native_launched'] is result['license_probed'] is result['native_ports_observed'] is False
    assert result['release'] is None and records
    assert protocol.loads((tmp_path/'preflight-report.yaml').read_text())==result
    with pytest.raises(FileExistsError):b.run(tmp_path,preflight_only=True)


def test_preflight_mode_cannot_be_selected_by_truthy_nonboolean(tmp_path):
    with pytest.raises(ValueError,match='explicit Boolean'):
        b.run(tmp_path,preflight_only=1)


@pytest.mark.parametrize('change',['extra_file','changed_file','source_flag','missing_manifest_member','duplicate_payload','wrong_identity','escaped_project'])
def test_changed_source_workspaces_or_rosters_fail(tmp_path,change):
    config,descriptor=fixture(tmp_path);project=descriptor['projects'][0]
    if change=='extra_file':(tmp_path/'active-projects/0000/extra').write_text('unexpected')
    elif change=='changed_file':(tmp_path/'active-projects/0000/model.aedt').write_text('changed')
    elif change=='source_flag':
        source=protocol.loads(config['paths']['simir.yaml'].read_text());source['excitations'][0]['waveform']['renormalize']=False
        config['paths']['simir.yaml'].write_text(protocol.dumps(source))
    elif change=='missing_manifest_member':config['manifest']['files'].clear()
    elif change=='duplicate_payload':project['payload'].append(copy.deepcopy(project['payload'][0]))
    elif change=='wrong_identity':project['source_identity']='b'*64
    else:project['active_relative']='../model.aedt'
    config['paths']['floquet-observation.yaml'].write_text(protocol.dumps(descriptor))
    with pytest.raises(ValueError):b.validate_batch(config)


def test_worker_has_no_native_launch_at_import_and_no_build_solve_or_save_calls():
    tree=ast.parse(Path(b.__file__).read_text())
    for node in tree.body:
        if isinstance(node,(ast.Expr,ast.Assign,ast.AnnAssign)):
            assert not any(isinstance(n,ast.Call) for n in ast.walk(node))
    calls=[n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
    assert not {'Save','SaveAs','AnalyzeAll','Analyze','analyze_setup','save_project','build_one'} & set(calls)
