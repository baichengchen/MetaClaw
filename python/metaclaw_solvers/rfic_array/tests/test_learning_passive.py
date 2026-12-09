from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import learning_passive as passive

REPO = Path(__file__).resolve().parents[4]
SOURCE = REPO/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


def seed(tmp_path, edit=None):
    request={'method_id':'filter.ladder','method_version':'6.0.0',
        'inputs':{'family':'butterworth','type':'lp','order':3,'rOhm':50,'f1Hz':60e9},
        'component_values':{} if edit is None else {'C1':edit}}
    source=tmp_path/'method.json';out=tmp_path/'seed.json'
    source.write_text(json.dumps(request))
    subprocess.run([shutil.which('node'),str(REPO/'shared/rf-learning/cli.mjs'),
        'physical-seed',str(source),str(out)],check=True)
    return json.loads(out.read_text())


def binding(name):
    return dict(project_id='learning_project',design_id='learning_design',
        design_revision_id='revision_'+name,architecture='monolithic_on_die',
        job_id=name,artifact_id='learning_'+name,component_id='C1')


def test_canonical_cli_rejects_tampered_target(tmp_path):
    value=seed(tmp_path);value['targets'][1]['requested_value']*=2
    source=tmp_path/'tampered.json';source.write_text(json.dumps(value))
    result=subprocess.run([shutil.which('node'),str(REPO/'shared/rf-learning/cli.mjs'),
        'validate-seed',str(source),str(tmp_path/'unexpected.json')],capture_output=True,text=True)
    assert result.returncode != 0 and 'differs from' in result.stderr
    assert not (tmp_path/'unexpected.json').exists()


@pytest.mark.parametrize('value',[0,-1,float('nan'),float('inf'),True])
def test_bad_target_is_rejected_without_process_work(value):
    target={'schema':'metahz.learning-physical-seed/1','physical_qualified':False,
        'process_binding':None,'targets':[{'component_id':'C1','kind':'C','unit':'F','requested_value':value}]}
    with pytest.raises(ValueError):passive.select_target(target,'C1')


def test_real_pcell_edit_changes_geometry_and_keeps_analysis_unexecuted(tmp_path):
    pytest.importorskip('pya');pytest.importorskip('cni.dlo')
    if not SOURCE.is_dir():pytest.skip('Admitted local PDK required for process integration')
    first=tmp_path/'first';second=tmp_path/'second';first.mkdir();second.mkdir()
    a=seed(first);target=next(p for p in a['targets'] if p['component_id']=='C1')['requested_value']
    b=seed(second,target*1.2)
    runtime_binding=binding('94b23a1e35b5')
    r1=passive.build(a,'C1',first/'physical',pdk_source=SOURCE,design_binding=runtime_binding)
    assert r1['design_binding']==runtime_binding
    r2=passive.build(b,'C1',second/'physical',pdk_source=SOURCE,design_binding=binding('b'))
    assert r1['sizing']['width_m'] != r2['sizing']['width_m']
    assert (first/'physical/geometry.gds').read_bytes() != (second/'physical/geometry.gds').read_bytes()
    assert r1['scene']['flattened_shapes'] != r2['scene']['flattened_shapes']
    for result in (r1,r2):
        assert result['model']=='cap_cmim' and result['native_status']=='NOT_EXECUTED'
        assert result['electrical_status']=='NOT_EXECUTED' and result['physical_qualified'] is False
        assert {p['terminal'] for p in result['terminals']}=={'PLUS','MINUS'}
        assert all(p['reference_terminal_id'] for p in result['terminals'])
        assert result['ownership']['duplicate_em_core'] is False
        assert result['invalidated_descendants']==['prior_native_extraction','prior_electrical_result','prior_em_result']
    with pytest.raises(FileExistsError):
        passive.build(a,'C1',first/'physical',pdk_source=SOURCE,design_binding=binding('a'))
    bad=deepcopy(a);bad['targets'][1]['requested_value']=1
    with pytest.raises(ValueError,match='outside declared process domain'):
        passive.build(bad,'C1',tmp_path/'unreachable',pdk_source=SOURCE,design_binding=binding('bad'))
    assert not (tmp_path/'unreachable').exists()


def boundary_seed():
    return {'schema':'metahz.learning-physical-seed/1','physical_qualified':False,
        'process_binding':None,'targets':[{'component_id':'C1','kind':'C','unit':'F',
            'requested_value':1.061032953945969e-13}]}


def test_owned_cli_digit_leading_job_reaches_pcell_boundary_unchanged(tmp_path,monkeypatch):
    """Actual runtime job shape; synthetic boundary only, no native/PDK work."""
    from metaclaw_solvers.rfic_array import process_geometry_worker
    request={'job_id':'94b23a1e35b5','project':{'project_id':'learning_project',
        'design_id':'learning_design','revision':{'design_revision_id':'revision_live'},
        'architecture':'monolithic_on_die'},'learning':{'seed':boundary_seed(),
        'component_id':'C1'},'learning_engine':{'geometry_engine':{'synthetic':True}}}
    request_path=tmp_path/'request.yaml';seed_path=tmp_path/'seed.yaml'
    yaml_io.write_yaml(request_path,request);yaml_io.write_yaml(seed_path,request['learning']['seed'])
    monkeypatch.setattr(process_geometry_worker,'inspect_engine',lambda _: {'pdk_source':str(tmp_path)})
    entered=[]
    class PcellBoundaryReached(Exception):pass
    original=passive.build
    def observed_build(*args,**kwargs):
        entered.append(kwargs['design_binding'].copy())
        return original(*args,**kwargs)
    def stop_before_pdk(_):raise PcellBoundaryReached
    monkeypatch.setattr(passive,'build',observed_build)
    monkeypatch.setattr(passive.physical_components,'_pdk',stop_before_pdk)
    monkeypatch.setattr(sys,'argv',['learning_passive','--request',str(request_path),
        '--seed',str(seed_path),'--out',str(tmp_path/'physical'),'--result',str(tmp_path/'result.json')])
    with pytest.raises(PcellBoundaryReached):passive.main()
    assert entered==[dict(project_id='learning_project',design_id='learning_design',
        design_revision_id='revision_live',architecture='monolithic_on_die',
        job_id='94b23a1e35b5',artifact_id='learning_94b23a1e35b5',component_id='C1')]
    assert not (tmp_path/'physical').exists() and not (tmp_path/'result.json').exists()


@pytest.mark.parametrize('key,value',[
    ('job_id','94b23a1e35b'),('job_id','94b23a1e35b56'),('job_id','94b23a1e35bG'),
    ('job_id','../94b23a1e35b5'),('job_id',94),('component_id','94b23a1e35b5'),
    ('project_id','94b23a1e35b5'),('artifact_id','94b23a1e35b5')])
def test_runtime_job_exception_does_not_weaken_other_identity_domains(tmp_path,monkeypatch,key,value):
    bound=binding('baseline');bound[key]=value
    entered=[]
    monkeypatch.setattr(passive.physical_components,'_pdk',lambda _: entered.append(True))
    with pytest.raises(ValueError):
        passive.build(boundary_seed(),'C1',tmp_path/'physical',pdk_source=tmp_path,design_binding=bound)
    assert entered==[] and not (tmp_path/'physical').exists()
