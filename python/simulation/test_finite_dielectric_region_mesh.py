import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from simulation.adapters.hfss_construction.finite_dielectric_contract import build_reference
from simulation.adapters.hfss_construction.finite_dielectric_reference import construction_simir
from simulation.adapters.hfss_construction.finite_dielectric_region_mesh import apply_control

class RegionMeshTests(unittest.TestCase):
 def inputs(self):
  request={'case':'pla_2x2_60ghz_v1','refinement':'fine_vacuum'}
  scene=construction_simir(build_reference(request),created_at='2026-11-06T00:00:00+00:00')
  build={'mesh_refinements':[{'name':'pla','assignment_names':['cell_0_0'],'maximum_length':'0.15mm','maximum_elements':None,'inside_selection':True}],
    'pre_union_mesh_selections':[],'setups':[]}
  app=SimpleNamespace(oeditor=SimpleNamespace(GetModelUnits=lambda:'mm'),odesign=SimpleNamespace(GetModule=lambda _:object()),save_project=Mock(return_value=True))
  helper=SimpleNamespace(native_length_mesh_readback=Mock(return_value={'operations':[]}))
  return request,scene,build,app,helper
 def test_exact_supported_operation_and_save_order(self):
  req,scene,build,app,helper=self.inputs()
  with TemporaryDirectory() as d:
   out=Path(d)/'test.aedt';out.write_text('test')
   events=[]
   app.save_project.side_effect=lambda _:events.append('save') or True
   def saved(*a):events.append('verify_saved');return {'sha256':'bound'}
   with patch('simulation.adapters.hfss_construction.finite_dielectric_region_mesh.assign_length',return_value={'immediate_readback':{'verified':True}}) as assign,patch('simulation.adapters.hfss_construction.finite_dielectric_region_mesh.verify_saved_mesh',side_effect=saved),patch('simulation.adapters.hfss_construction.finite_dielectric_region_mesh.verify_saved_setups',return_value={'sha256':'bound'}),patch('simulation.adapters.hfss_construction.batch_worker.sha',return_value='bound'):
    result=apply_control(app,scene,req,build,out,helper)
   self.assertEqual(events,['save','verify_saved']);self.assertTrue(result['fresh_reopen_required'])
   self.assertFalse(result['solve_performed']);self.assertFalse(result['mesh_generated'])
   self.assertEqual(assign.call_args.args[2],['Region']);self.assertEqual(assign.call_args.args[1]['maximum_length_expr'],'0.5mm')
   self.assertIsNone(assign.call_args.args[1]['maximum_elements']);self.assertEqual(len(build['mesh_refinements']),2)
 def test_tamper_and_existing_pla_change_refused_before_native(self):
  for kind in ('source','pla','extra'):
   req,scene,build,app,helper=self.inputs()
   if kind=='source':scene['metadata']['finite_reference_region_mesh']['target']='cell_0_0'
   elif kind=='pla':build['mesh_refinements'][0]['maximum_length']='0.2mm'
   else:build['mesh_refinements'].append(dict(build['mesh_refinements'][0]))
   with patch('simulation.adapters.hfss_construction.finite_dielectric_region_mesh.assign_length') as assign:
    with self.assertRaises(ValueError):apply_control(app,scene,req,build,Path('unused'),helper)
    assign.assert_not_called();app.save_project.assert_not_called()
 def test_conditioned_save_rechecks_mesh_setup_and_live_roster(self):
  from simulation.adapters.hfss_construction.finite_dielectric_region_mesh import verify_conditioned_save
  req,scene,build,app,helper=self.inputs();app.oproject=object()
  build['mesh_refinements'].append({'name':'reference_vacuum_length','assignment_names':['Region'],'maximum_length':'0.5mm','maximum_elements':None,'inside_selection':True})
  build['native_mesh_readback']={'operations':[]}
  reference=build_reference(req)
  with patch('simulation.adapters.hfss_construction.finite_dielectric_region_mesh.verify_saved_mesh',return_value={'sha256':'bound'}) as mesh,patch('simulation.adapters.hfss_construction.finite_dielectric_region_mesh.verify_saved_setups',return_value={'sha256':'bound'}) as setup,patch('simulation.adapters.hfss_construction.mesh_operations.verify_reopened_mesh',return_value={'verified':True}) as live,patch('simulation.adapters.hfss_construction.batch_worker.sha',return_value='bound'):
   result=verify_conditioned_save(app,reference,build,Path('unused'))
   self.assertTrue(result['verified']);mesh.assert_called_once();setup.assert_called_once();live.assert_called_once()
   mesh.return_value={'sha256':'changed'}
   with self.assertRaises(RuntimeError):verify_conditioned_save(app,reference,build,Path('unused'))
  build['mesh_refinements'][1]['maximum_length']='0.6mm'
  with self.assertRaises(ValueError):verify_conditioned_save(app,reference,build,Path('unused'))
if __name__=='__main__':unittest.main()
