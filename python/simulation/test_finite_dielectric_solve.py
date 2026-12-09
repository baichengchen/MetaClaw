import copy,unittest
from simulation.adapters.hfss_construction.finite_dielectric_solve import validate_mode,validate_source,MODE,source_arguments
from simulation.adapters.hfss_construction.finite_dielectric_contract import build_reference
from simulation.adapters.hfss_construction.finite_dielectric_reference import construction_simir

class AdmissionTests(unittest.TestCase):
 def setUp(self):
  self.request={'case':'pla_2x2_60ghz_v1','refinement':'coarse'}
  self.config={'manifest':{'finite_reference':{'mode':MODE,'request':self.request}},'runtime_version':'2024.2','jobs':[{}],'native_validation_policy':None,'paths':{}}
 def test_only_explicit_paired_mode(self):
  self.assertEqual(validate_mode(self.config,True),self.request)
  with self.assertRaises(ValueError):validate_mode(self.config,False)
  generic=copy.deepcopy(self.config);generic['manifest']={}
  self.assertIsNone(validate_mode(generic,False))
  with self.assertRaises(ValueError):validate_mode(generic,True)
 def test_preparation_fence_and_mixed_jobs(self):
  for mutate in (lambda c:c['manifest'].update(preparation_only=True),lambda c:c.update(jobs=[{},{}]),lambda c:c['paths'].update({'normalization-map.yaml':'x'}),lambda c:c.update(runtime_version='2025.2')):
   c=copy.deepcopy(self.config);mutate(c)
   with self.assertRaises(ValueError):validate_mode(c,True)
 def test_exact_source_rebuild(self):
  ref=build_reference(self.request);s=construction_simir(ref,created_at='2026-11-06T00:00:00Z')
  self.assertEqual(validate_source(s,self.request),ref)
  s['nodes'][0]['geometry']['parameters']['size'][2]=8
  with self.assertRaises(ValueError):validate_source(s,self.request)
 def test_port_free_source_units(self):
  args=source_arguments();self.assertIn('TotalFields',args[0]);self.assertIn('1V_per_meter',args[1]);self.assertNotIn('1W',str(args))


class MemoryAdmissionTests(unittest.TestCase):
 def test_reference_memory_cap_is_fixed(self):
  from pathlib import Path
  from simulation.adapters.hfss_construction.model_preparation_cli import _run_owned_command
  with self.assertRaisesRegex(ValueError,'fixed 16 GiB'):
   _run_owned_command([],Path('.'),role='finite-reference-dispatch',timeout=1,memory_bytes=1024**3)

if __name__=='__main__':unittest.main()
