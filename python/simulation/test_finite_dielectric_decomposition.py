import unittest
from unittest.mock import patch
from types import SimpleNamespace
from simulation.adapters.hfss_construction.finite_dielectric_decomposition import source_state,export_decomposition
class Sol:
 def __init__(self):self.kind='TotalFields';self.mag='1V_per_meter';self.phase='0deg';self.ignore=False
 def GetAllSources(self):return ['reference_plane_wave']
 def GetAllSourceMagnitudes(self):return [self.mag]
 def GetAllSourcePhases(self):return [self.phase]
 def GetFieldType(self):return self.kind
 def GetIncludePortPostProcessing(self):return False
 def EditSources(self,args):
  if not self.ignore:self.kind=args[0][1]
class Tests(unittest.TestCase):
 def test_native_units_and_wrong_sources(self):
  s=Sol();h=SimpleNamespace(osolution=s);self.assertEqual(source_state(h)['field_type'],'TotalFields')
  for mag in ('2V_per_meter','1W','nan'):
   s.mag=mag
   with self.assertRaises(RuntimeError):source_state(h)
  s.mag='1V_per_meter';s.phase='1deg'
  with self.assertRaises(RuntimeError):source_state(h)
 def test_failure_restores_original_selector(self):
  s=Sol();h=SimpleNamespace(osolution=s,odesign=SimpleNamespace(GetModule=lambda _:None))
  from pathlib import Path
  with patch('simulation.adapters.hfss_construction.finite_dielectric_decomposition.export_complex_probes',side_effect=RuntimeError('export failure')):
   with self.assertRaisesRegex(RuntimeError,'export failure'):
    export_decomposition(h,{},root=Path('.'),audit=lambda:{},retain=lambda *a:{},stage=lambda _:None,persist=lambda _:None)
  self.assertEqual(s.kind,'TotalFields')
 def test_ignored_selector_fails_closed(self):
  s=Sol();s.ignore=True;h=SimpleNamespace(osolution=s,odesign=SimpleNamespace(GetModule=lambda _:None))
  from pathlib import Path
  with patch('simulation.adapters.hfss_construction.finite_dielectric_decomposition.export_complex_probes',return_value={}):
   with self.assertRaisesRegex(RuntimeError,'did not change exactly'):
    export_decomposition(h,{},root=Path('.'),audit=lambda:{},retain=lambda *a:{},stage=lambda _:None,persist=lambda _:None)
  self.assertEqual(s.kind,'TotalFields')

def test_unplanned_decomposition_ladder_rejected_before_native_read():
 from simulation.adapters.hfss_construction.finite_dielectric_decomposition import export_decomposition
 import pytest
 with pytest.raises(ValueError):
  export_decomposition(None,{},root=None,audit=None,retain=None,stage=None,persist=None,panels=(64,))
