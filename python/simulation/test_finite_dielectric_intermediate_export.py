import copy
from unittest.mock import patch
import pytest
from simulation.adapters.hfss_construction.finite_dielectric_resources import limits,require_job_proof
from simulation.adapters.hfss_construction.finite_dielectric_solve import validate_mode,MODE
from simulation.adapters.hfss_construction.finite_dielectric_reference import verify_retained_probes

def config():return {'manifest':{'finite_reference':{'mode':MODE,'request':{'case':'pla_2x2_60ghz_v1','refinement':'fine_vacuum_intermediate'},'resources':'vacuum128_intermediate_export','checkpoint':True,'export_only':True}},'runtime_version':'2024.2','jobs':[{}],'native_validation_policy':None,'paths':{}}

def test_exact_export_only_profile_and_job_guard():
 c=config();p=limits(c);validate_mode(c,True)
 assert p['memory_bytes']==128*2**30 and p['reserve_bytes']==128*2**30 and p['cpu_limit']==4
 assert p['analyze_seconds']==0 and p['execution_enabled']
 with patch('metaclaw_core.owned_process.verify_current_windows_job_limits',return_value={'verified':True}) as guard:
  assert require_job_proof(c)['verified'];guard.assert_called_once_with(max_memory_bytes=128*2**30,max_cpu_equivalents=4)

@pytest.mark.parametrize('change',['checkpoint','export_only','refinement','preparation','original_solve_profile'])
def test_export_cannot_widen_solve_or_other_reference(change):
 c=config();m=c['manifest']['finite_reference']
 if change in ('checkpoint','export_only'):m[change]=False
 elif change=='refinement':m['request']['refinement']='fine_vacuum'
 elif change=='preparation':c['manifest']['preparation_only']=True
 else:m['resources']='vacuum128_intermediate'
 with pytest.raises(ValueError):validate_mode(c,True)

def test_reopened_probe_equality_is_exact_and_required():
 f={'points_m':[[0,0,0]],'E_ri':[[[1.,0.]]],'H_ri':[[[.1,0.]]],'phasor':'exp(+jwt)','field':'total','normalization':'unit_incident_electric_field_V_per_m'}
 assert verify_retained_probes(f,copy.deepcopy(f))['verified']
 for key in f:
  altered=copy.deepcopy(f);altered[key]=None
  with pytest.raises(ValueError):verify_retained_probes(altered,f)
 with pytest.raises(ValueError):verify_retained_probes(f,None)


def test_final_save_mesh_setup_proof_precedes_exports_and_fails_closed():
 import ast
 import inspect
 from types import SimpleNamespace
 from simulation.adapters.hfss_construction.finite_dielectric_solve import run_case
 tree=ast.parse(inspect.getsource(run_case))
 body=next(n for n in tree.body[0].body if isinstance(n,ast.Try)).body
 first=next(i for i,n in enumerate(body) if 'Solved reference did not save' in ast.unparse(n))
 last=next(i for i,n in enumerate(body) if "stage('reference_export_complex_probes')"==ast.unparse(n))
 fragment=compile(ast.fix_missing_locations(ast.Module(body=body[first:last+1],type_ignores=[])),'final_export_guard','exec')
 events=[];source={k:'unchanged' for k in ('electric_vector_decimal','propagation_vector_decimal','origin_model_decimal','native_source_entry','native_field_type')};report={'source_before':source}
 values={'__package__':'simulation.adapters.hfss_construction','hfss':SimpleNamespace(save_project=lambda _:events.append('save') or True),
  'project':'bound.aedt','export_only':True,'reference':{'request':{'refinement':'fine_vacuum_intermediate'}},
  'construction_records':{'sealed':True},'report':report,'persist':lambda:events.append('persist'),
  'audit':lambda:events.append('audit') or dict(source),'stage':lambda _:events.append('export')}
 with patch('simulation.adapters.hfss_construction.finite_dielectric_region_mesh.verify_conditioned_save',side_effect=lambda *a:events.append('mesh') or {'verified':True}) as guard:
  exec(fragment,values)
  assert events==['save','mesh','persist','audit','export']
  guard.assert_called_once_with(values['hfss'],values['reference'],values['construction_records'],'bound.aedt')
  assert report['final_export_mesh_setup']=={'verified':True}
 events.clear()
 with patch('simulation.adapters.hfss_construction.finite_dielectric_region_mesh.verify_conditioned_save',side_effect=RuntimeError('changed final bytes')):
  with pytest.raises(RuntimeError,match='changed final bytes'):exec(fragment,values)
  assert events==['save']


def test_disabled_export_admission_still_refuses():
 from simulation.adapters.hfss_construction.finite_dielectric_resources import admit
 with patch('simulation.adapters.hfss_construction.finite_dielectric_resources.inspect_capacity',return_value={'plan':{'execution_enabled':False}}):
  with pytest.raises(RuntimeError,match='disabled'):admit(config())


def test_missing_profile_is_closed_and_authorized():
 c=config();c['manifest']['finite_reference']['resources']='vacuum128_intermediate_missing'
 p=limits(c);validate_mode(c,True)
 assert p['execution_enabled'] is True and p['analyze_seconds']==0
 assert p['overall_seconds']==11400 and p['cpu_limit']==4 and p['memory_bytes']==128*2**30
 for key in ('checkpoint','export_only'):
  wrong=copy.deepcopy(c);wrong['manifest']['finite_reference'][key]=False
  with pytest.raises(ValueError):validate_mode(wrong,True)
 wrong=copy.deepcopy(c);wrong['manifest']['finite_reference']['request']['refinement']='fine_vacuum'
 with pytest.raises(ValueError):validate_mode(wrong,True)
 with patch('metaclaw_core.owned_process.verify_current_windows_job_limits',return_value={'verified':True}) as guard:
  assert require_job_proof(c)['verified'];guard.assert_called_once()


def test_q80_profile_exact_authorized_no_solve_or_default_widening():
 from simulation.adapters.hfss_construction.finite_dielectric_resources import PROFILES
 c=config();c['manifest']['finite_reference']['resources']='vacuum128_intermediate_q80'
 plan=limits(c);validate_mode(c,True)
 assert plan['execution_enabled'] is True and plan['analyze_seconds']==0
 assert plan['overall_seconds']==11400 and plan['memory_bytes']==128*2**30 and plan['cpu_limit']==4
 assert PROFILES['vacuum128_intermediate_missing']['execution_enabled'] is True
 for key in ('checkpoint','export_only'):
  bad=copy.deepcopy(c);bad['manifest']['finite_reference'][key]=False
  with pytest.raises(ValueError):validate_mode(bad,True)
 bad=copy.deepcopy(c);bad['manifest']['finite_reference']['request']['refinement']='fine'
 with pytest.raises(ValueError):validate_mode(bad,True)
 with patch('metaclaw_core.owned_process.verify_current_windows_job_limits',return_value={'verified':True}) as guard:
  assert require_job_proof(c)['verified'];guard.assert_called_once()
