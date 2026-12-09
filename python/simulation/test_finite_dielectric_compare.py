import copy,unittest
from simulation.adapters.hfss_construction.finite_dielectric_compare import compare
from simulation.adapters.hfss_construction.finite_dielectric_contract import PROBES_MM
class ComparisonTests(unittest.TestCase):
 def data(self):
  points=[[x*1e-3 for x in p] for p in PROBES_MM]
  e=[[[1.,0.],[0.,0.],[0.,0.]] for _ in points]
  h=[[[0.,0.],[1/376.730313668,0.],[0.,0.]] for _ in points]
  a={'points_m':points,'phasor':'exp(+jwt)','field':'total','normalization':'unit_incident_electric_field_V_per_m','E_ri':e,'H_ri':h}
  b={'probe_points_m':points,'phasor_convention':'exp(+i omega t)','components':['Ex','Ey','Ez','Hx','Hy','Hz'],'window_b':[v for i in range(7) for v in e[i]+h[i]]}
  return a,b
 def test_equal_does_not_grant_qualification(self):
  a,b=self.data();r=compare(a,b);self.assertTrue(r['raw_agreement_below_one_percent']);self.assertFalse(r['scientifically_qualified']);self.assertFalse(r['fit_applied'])
 def test_phase_and_amplitude_are_not_fit(self):
  for pair in ([-1.,0.],[1.02,0.],[0.,1.]):
   a,b=self.data();b['window_b'][0]=pair;self.assertFalse(compare(a,b)['raw_agreement_below_one_percent'])
 def test_coordinates_and_nonfinite_rejected(self):
  a,b=self.data();b=copy.deepcopy(b);b['probe_points_m'][0][0]=.001
  with self.assertRaises(ValueError):compare(a,b)
  a,b=self.data();b['window_b'][0]=[float('nan'),0]
  with self.assertRaises(ValueError):compare(a,b)
if __name__=='__main__':unittest.main()
