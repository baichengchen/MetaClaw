import unittest
from datetime import datetime
from simulation.adapters.hfss_construction.finite_dielectric_profile import converged_profile,fresh_converged_profile
class ProfileTests(unittest.TestCase):
 def raw(self):return '''HFSS Profile
 Solution Process Start Time: 11/06/2026 01:00:00, Host: local
 Adaptive Meshing Terminated abnormally
 Solution Process Start Time: 11/06/2026 02:00:00, Host: local
 Adaptive Pass 5 Frequency: 60GHz
 Matrix Solve 00:00:01 00:00:01 1G Matrix size: 100
 Field Recovery 00:00:01
 Max Mag. Delta E: 0.00261
 Adaptive Pass 6 Frequency: 60GHz
 Matrix Solve 00:00:01 00:00:01 1G Matrix size: 101
 Field Recovery 00:00:01
 Max Mag. Delta E: 0.00440
 Adaptive Passes converged
 Solution Process Stop Time: 11/06/2026 02:01:00, Status: Normal Completion
'''
 def test_history_preserved_latest_convergence(self):
  r=converged_profile(self.raw());self.assertEqual(r['history_sections'],2);self.assertEqual(r['final_pass'],6);self.assertFalse(r['scientifically_qualified'])
 def test_nonconvergence_and_stale_window_fail(self):
  for raw in (self.raw().replace('0.00440','0.0051'),self.raw().replace('Normal Completion','Abnormal Completion'),self.raw().replace('Adaptive Passes converged','not converged')):
   with self.assertRaises(ValueError):converged_profile(raw)
  with self.assertRaises(ValueError):fresh_converged_profile(self.raw(),datetime(2026,11,6,3),datetime(2026,11,6,4))
  with self.assertRaises(ValueError):fresh_converged_profile(self.raw(),datetime(2026,11,6,2),datetime(2026,11,6,2,2),prior_raw=self.raw())
 def test_actual_call_window(self):
  self.assertTrue(fresh_converged_profile(self.raw(),datetime(2026,11,6,2),datetime(2026,11,6,2,2))['fresh_native_matrix_solve'])
if __name__=='__main__':unittest.main()

class FreshProfileTests(ProfileTests):
 def test_first_mesh_without_delta_is_not_counted_as_converged(self):
  raw=self.raw().replace('Adaptive Pass 5 Frequency: 60GHz','Adaptive Pass 1 Frequency: 60GHz\n Matrix Solve initial\n Field Recovery initial\n Adaptive Pass 2 Frequency: 60GHz').replace('Adaptive Pass 6 Frequency: 60GHz','Adaptive Pass 3 Frequency: 60GHz')
  r=converged_profile(raw)
  self.assertEqual(r['last_two_passes'],[(2,.00261),(3,.00440)])
  with self.assertRaises(ValueError):converged_profile(raw.replace('Max Mag. Delta E: 0.00261',''))
