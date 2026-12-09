"""No native launch: separately bound intermediate vacuum mesh admission."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock,patch
import pytest
from simulation.adapters.hfss_construction.finite_dielectric_contract import build_reference,validate_reference
from simulation.adapters.hfss_construction.finite_dielectric_reference import construction_simir
from simulation.adapters.hfss_construction.finite_dielectric_resources import limits,admit,require_job_proof,require_reference_desktop
from simulation.adapters.hfss_construction.finite_dielectric_region_mesh import apply_control
from simulation.adapters.hfss_construction.finite_dielectric_solve import validate_source,MODE

REQUEST={'case':'pla_2x2_60ghz_v1','refinement':'fine_vacuum_intermediate'}
def config():return {'root':'.','manifest':{'finite_reference':{'mode':MODE,'request':dict(REQUEST),'resources':'vacuum128_intermediate','checkpoint':False,'export_only':False}}}

def test_only_mesh_refinement_changes():
 a=build_reference({'case':REQUEST['case'],'refinement':'fine_vacuum'});b=build_reference(REQUEST)
 assert b['mesh']['region_max_edge_mm']==1.0
 a['request']=b['request'];a['mesh']['region_max_edge_mm']=1.0
 assert a==b
 validate_reference(b)
 s=construction_simir(b,created_at='2026-11-07T00:00:00+00:00');validate_source(s,REQUEST)
 assert s['metadata']['finite_reference_region_mesh']['maximum_length_mm']==1.0
 s['metadata']['finite_reference_region_mesh']['maximum_length_mm']=.5
 with pytest.raises(ValueError):validate_source(s,REQUEST)

@pytest.mark.parametrize('profile',['initial16','extended64','vacuum128','arbitrary'])
def test_cross_profile_refused(profile):
 c=config();c['manifest']['finite_reference']['resources']=profile
 with pytest.raises(ValueError):limits(c)

@pytest.mark.parametrize('key',['checkpoint','export_only'])
def test_no_continuation_or_export(key):
 c=config();c['manifest']['finite_reference'][key]=True
 with pytest.raises(ValueError):limits(c)

def test_limits_and_explicitly_approved_execution():
 c=config();p=limits(c)
 assert (p['memory_bytes'],p['reserve_bytes'],p['scratch_bytes'])==(128*2**30,128*2**30,40*2**30)
 assert (p['cpu_limit'],p['analyze_seconds'],p['overall_seconds'])==(4,10800,11400)
 assert p['execution_enabled'] is True
 with patch('psutil.virtual_memory',return_value=SimpleNamespace(total=768*2**30,available=500*2**30)),patch('shutil.disk_usage',return_value=SimpleNamespace(free=100*2**30)):
  assert admit(c)['admitted']
  from simulation.adapters.hfss_construction.finite_dielectric_resources import PROFILES
  with patch.dict(PROFILES['vacuum128_intermediate'],execution_enabled=False):
   with pytest.raises(RuntimeError,match='execution is disabled'):admit(c)

def test_same_exact_job_and_desktop_guards():
 with patch('metaclaw_core.owned_process.verify_current_windows_job_limits',return_value={'verified':True}) as job,patch('metaclaw_core.owned_process.verify_current_windows_job_member',return_value={'verified':True}) as member:
  require_job_proof(config());require_reference_desktop(build_reference(REQUEST),pid=123,creation_time=100.5)
  job.assert_called_once_with(max_memory_bytes=128*2**30,max_cpu_equivalents=4)
  member.assert_called_once_with(expected_pid=123,expected_creation_time=100.5,max_memory_bytes=128*2**30,max_cpu_equivalents=4)

def test_native_assignment_is_exact_one_mm():
 ref=build_reference(REQUEST);scene=construction_simir(ref,created_at='2026-11-07T00:00:00+00:00')
 build={'mesh_refinements':[{'name':'pla','assignment_names':['cell_0_0'],'maximum_length':'0.15mm','maximum_elements':None,'inside_selection':True}], 'pre_union_mesh_selections':[],'setups':[]}
 app=SimpleNamespace(oeditor=SimpleNamespace(GetModelUnits=lambda:'mm'),odesign=SimpleNamespace(GetModule=lambda _:object()),save_project=Mock(return_value=True))
 helper=SimpleNamespace(native_length_mesh_readback=Mock(return_value={'operations':[]}))
 with TemporaryDirectory() as d:
  out=Path(d)/'test.aedt';out.write_text('test')
  with patch('simulation.adapters.hfss_construction.finite_dielectric_region_mesh.assign_length',return_value={'immediate_readback':{'verified':True}}) as assign,patch('simulation.adapters.hfss_construction.finite_dielectric_region_mesh.verify_saved_mesh',return_value={'sha256':'bound'}),patch('simulation.adapters.hfss_construction.finite_dielectric_region_mesh.verify_saved_setups',return_value={'sha256':'bound'}),patch('simulation.adapters.hfss_construction.batch_worker.sha',return_value='bound'):
   apply_control(app,scene,REQUEST,build,out,helper)
  assert assign.call_args.args[1]['maximum_length_expr']=='1mm'
  assert assign.call_args.args[2]==['Region']
  assert build['mesh_refinements'][0]['maximum_length']=='0.15mm'


def test_conditioned_readback_cannot_reuse_half_mm_record():
 from simulation.adapters.hfss_construction.finite_dielectric_region_mesh import verify_conditioned_save
 ref=build_reference(REQUEST)
 build={'mesh_refinements':[{'name':'pla','assignment_names':['cell_0_0'],'maximum_length':'0.15mm','maximum_elements':None,'inside_selection':True},{'name':'reference_vacuum_length','assignment_names':['Region'],'maximum_length':'0.5mm','maximum_elements':None,'inside_selection':True}], 'native_mesh_readback':{'operations':[]},'setups':[]}
 with pytest.raises(ValueError,match='exact PLA/Region'):verify_conditioned_save(SimpleNamespace(),ref,build,Path('unused'))
 build['mesh_refinements'][1]['maximum_length']='1mm'
 with patch('simulation.adapters.hfss_construction.finite_dielectric_region_mesh.verify_saved_mesh',return_value={'sha256':'bound'}),patch('simulation.adapters.hfss_construction.finite_dielectric_region_mesh.verify_saved_setups',return_value={'sha256':'bound'}),patch('simulation.adapters.hfss_construction.mesh_operations.verify_reopened_mesh',return_value={'verified':True}),patch('simulation.adapters.hfss_construction.batch_worker.sha',return_value='bound'):
  assert verify_conditioned_save(SimpleNamespace(oproject=object()),ref,build,Path('unused'))['verified']
