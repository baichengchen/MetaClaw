import unittest
from types import SimpleNamespace
from unittest.mock import patch
from simulation.adapters.hfss_construction.finite_dielectric_resources import limits,admit
from simulation.adapters.hfss_construction.finite_dielectric_solve import validate_mode,MODE
class ResourceTests(unittest.TestCase):
 def config(self):return {'manifest':{'finite_reference':{'mode':MODE,'request':{'case':'pla_2x2_60ghz_v1','refinement':'coarse'},'resources':'extended64','checkpoint':True}},'root':'.','runtime_version':'2024.2','jobs':[{}],'native_validation_policy':None,'paths':{}}
 def test_closed_extended_profile(self):
  c=self.config();self.assertEqual(limits(c)['memory_bytes'],64*1024**3);self.assertEqual(limits(c)['analyze_seconds'],3600);validate_mode(c,True)
  c['manifest']['finite_reference']['resources']='unlimited'
  with self.assertRaises(ValueError):validate_mode(c,True)
 def test_reserve_gate(self):
  c=self.config()
  with patch('psutil.virtual_memory',return_value=SimpleNamespace(total=768*1024**3,available=191*1024**3)),patch('shutil.disk_usage',return_value=SimpleNamespace(free=100*1024**3)):
   with self.assertRaises(RuntimeError):admit(c)
  with patch('psutil.virtual_memory',return_value=SimpleNamespace(total=768*1024**3,available=193*1024**3)),patch('shutil.disk_usage',return_value=SimpleNamespace(free=100*1024**3)):
   self.assertTrue(admit(c)['admitted'])
 def test_vacuum_profile_is_closed_and_explicitly_enabled(self):
  from simulation.adapters.hfss_construction.finite_dielectric_contract import build_reference,validate_reference
  from simulation.adapters.hfss_construction.finite_dielectric_reference import construction_simir
  from simulation.adapters.hfss_construction.finite_dielectric_solve import validate_source
  c=self.config();m=c['manifest']['finite_reference'];m.update(resources='vacuum128',checkpoint=False)
  with self.assertRaises(ValueError):limits(c)
  m['request']['refinement']='fine_vacuum'
  plan=limits(c);self.assertEqual(plan['memory_bytes'],128*1024**3)
  self.assertEqual(plan['analyze_seconds'],10800);self.assertEqual(plan['overall_seconds'],11400)
  self.assertEqual(plan['scratch_bytes'],40*1024**3);self.assertTrue(plan['execution_enabled'])
  r=build_reference(m['request']);validate_reference(r)
  self.assertEqual(r['mesh']['max_cell_edge_mm'],.15);self.assertEqual(r['mesh']['region_max_edge_mm'],.5)
  scene=construction_simir(r,created_at='2026-11-06T00:00:00+00:00');validate_source(scene,m['request'])
  scene['metadata']['finite_reference_region_mesh']['maximum_length_mm']=.6
  with self.assertRaises(ValueError):validate_source(scene,m['request'])
  with patch('psutil.virtual_memory',return_value=SimpleNamespace(total=768*1024**3,available=500*1024**3)),patch('shutil.disk_usage',return_value=SimpleNamespace(free=100*1024**3)):
   self.assertTrue(admit(c)['admitted'])
   from simulation.adapters.hfss_construction.finite_dielectric_resources import PROFILES
   with patch.dict(PROFILES['vacuum128'],execution_enabled=False):
    with self.assertRaisesRegex(RuntimeError,'execution is disabled'):admit(c)
  m['checkpoint']=True
  with self.assertRaises(ValueError):limits(c)
  m['checkpoint']=False;m['resources']='extended64'
  with self.assertRaises(ValueError):limits(c)
 def test_vacuum_capacity_boundaries(self):
  from simulation.adapters.hfss_construction.finite_dielectric_resources import inspect_capacity
  c=self.config();m=c['manifest']['finite_reference'];m.update(resources='vacuum128',checkpoint=False);m['request']['refinement']='fine_vacuum'
  for ram,disk,accepted in ((255,100,False),(300,39,False),(256,40,True)):
   with patch('psutil.virtual_memory',return_value=SimpleNamespace(total=768*1024**3,available=ram*1024**3)),patch('shutil.disk_usage',return_value=SimpleNamespace(free=disk*1024**3)):
    if accepted:self.assertTrue(inspect_capacity(c)['admitted'])
    else:
     with self.assertRaises(RuntimeError):inspect_capacity(c)
 def test_current_job_proof_required_only_for_vacuum_profile(self):
  from simulation.adapters.hfss_construction.finite_dielectric_resources import require_job_proof
  c=self.config()
  with patch('metaclaw_core.owned_process.verify_current_windows_job_limits',return_value={'verified':True}) as verify:
   self.assertIsNone(require_job_proof(c));verify.assert_not_called()
   m=c['manifest']['finite_reference'];m.update(resources='vacuum128',checkpoint=False);m['request']['refinement']='fine_vacuum'
   self.assertTrue(require_job_proof(c)['verified']);verify.assert_called_once_with(max_memory_bytes=128*1024**3,max_cpu_equivalents=4)
   verify.side_effect=RuntimeError('No exact current Job')
   with self.assertRaises(RuntimeError):require_job_proof(c)
 def test_direct_worker_and_supervisor_refuse_before_native_entry(self):
  from simulation.adapters.hfss_construction import batch_worker,supervisor
  c=self.config();m=c['manifest']['finite_reference'];m.update(resources='vacuum128',checkpoint=False);m['request']['refinement']='fine_vacuum'
  with patch.object(batch_worker,'validate_inputs',return_value=c),patch.object(batch_worker,'verify_module_bindings'),patch.object(batch_worker,'validate_license') as license_check,patch('simulation.adapters.hfss_construction.finite_dielectric_resources.require_job_proof',side_effect=RuntimeError('not in required Job')):
   with self.assertRaisesRegex(RuntimeError,'required Job'):batch_worker.run('.',finite_reference=True)
   license_check.assert_not_called()
  with patch.object(supervisor,'validate_inputs',return_value=c),patch.object(supervisor,'worker_arguments') as argv,patch.object(supervisor,'validate_license') as license_check,patch('simulation.adapters.hfss_construction.finite_dielectric_resources.require_job_proof',side_effect=RuntimeError('not in required Job')):
   with self.assertRaisesRegex(RuntimeError,'required Job'):supervisor.run('.')
   argv.assert_not_called();license_check.assert_not_called()
 def test_desktop_guard_uses_creation_bound_identity(self):
  from simulation.adapters.hfss_construction.finite_dielectric_resources import require_reference_desktop
  from simulation.adapters.hfss_construction.finite_dielectric_contract import build_reference
  with patch('metaclaw_core.owned_process.verify_current_windows_job_member',create=True,return_value={'verified':True}) as verify:
   old=build_reference({'case':'pla_2x2_60ghz_v1','refinement':'fine'})
   self.assertIsNone(require_reference_desktop(old,pid=123,creation_time=100.5));verify.assert_not_called()
   new=build_reference({'case':'pla_2x2_60ghz_v1','refinement':'fine_vacuum'})
   self.assertTrue(require_reference_desktop(new,pid=123,creation_time=100.5)['verified'])
   verify.assert_called_once_with(expected_pid=123,expected_creation_time=100.5,max_memory_bytes=128*1024**3,max_cpu_equivalents=4)
   verify.side_effect=RuntimeError('not same Job')
   with self.assertRaisesRegex(RuntimeError,'same Job'):require_reference_desktop(new,pid=123,creation_time=100.5)
 def test_preparation_cannot_be_resumed(self):
  c=self.config();c['manifest']['preparation_only']=True
  with self.assertRaises(ValueError):validate_mode(c,True)
if __name__=='__main__':unittest.main()
