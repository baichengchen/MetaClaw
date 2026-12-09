import tempfile, unittest
from pathlib import Path
from simulation.simir.finite_dielectric_plane_wave import build_reference
from simulation.adapters.hfss_construction.finite_dielectric_reference import source_simir,export_complex_probes,SOURCE_NAME

class Calculator:
    def CalcStack(self,x):pass
    def EnterQty(self,x):self.q=x
    def CalcOp(self,x):
        if x.startswith('Scalar'):self.axis=x[-1]
        else:self.part=x
    def ExportToFile(self,path,points,solution,intrinsics,options):
        rows=Path(points).read_text().splitlines()[1:]
        value=(1 if self.q=='E' else 10)+('XYZ'.index(self.axis))+(0 if self.part=='Real' else .25)
        Path(path).write_text('\n'.join(row+' '+str(value) for row in rows))

class LifecycleTests(unittest.TestCase):
    def setUp(self):self.reference=build_reference({'case':'pla_2x2_60ghz_v1','refinement':'coarse'})
    def source(self):return {'native_unit_source_verified':True,'saved_assignment_verified':True,'fresh_roster_verified':True,'native_field_type':'TotalFields','excitation_id':SOURCE_NAME}
    def test_source_explicit_plus_z_phase_zero(self):
        s=source_simir(self.reference)['excitations'][0]
        self.assertEqual(s['waveform']['propagation_vector'],[0,0,1]);self.assertEqual(s['phase']['value'],0)
    def test_all_complex_components_and_si_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=export_complex_probes(self.reference,Calculator(),solution='reference_setup : LastAdaptive',destination=Path(tmp)/'out',read_source=self.source)
            self.assertEqual(r['E_ri'][0],[[1,1.25],[2,2.25],[3,3.25]])
            self.assertEqual(r['H_ri'][0],[[10,10.25],[11,11.25],[12,12.25]])
            self.assertEqual(r['points_m'][0],[0,0,-.001]);self.assertEqual(len(r['native_files']),13)
            self.assertFalse(r['scientifically_qualified']);self.assertFalse(r['solve_performed_by_exporter'])
    def test_unverified_source_refused_before_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):export_complex_probes(self.reference,Calculator(),solution='reference_setup : LastAdaptive',destination=Path(tmp)/'out',read_source=lambda:{})
            self.assertFalse((Path(tmp)/'out').exists())
    def test_source_change_refused(self):
        calls=[]
        def source():
            calls.append(1);return {**self.source(),'generation':len(calls)}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):export_complex_probes(self.reference,Calculator(),solution='reference_setup : LastAdaptive',destination=Path(tmp)/'out',read_source=source)


class ConstructionTests(unittest.TestCase):
    def test_schema_and_exact_geometry(self):
        from simulation.adapters.hfss_construction.finite_dielectric_reference import construction_simir
        from metaclaw_core import yaml_io
        from jsonschema import Draft202012Validator
        r=build_reference({'case':'pla_2x2_60ghz_v1','refinement':'coarse'})
        s=construction_simir(r,created_at='2026-11-06T00:00:00Z')
        schema=yaml_io.read_yaml(Path(__file__).resolve().parents[2]/'src/agents/ir/simir.schema.yaml')
        Draft202012Validator(schema).validate(s)
        self.assertNotIn('canonical_design',s['metadata'])
        for cell,node in zip(r['cells'],s['nodes']):
            frame=next(x for x in s['frames'] if x['id']==node['frame'])
            reconstructed=[v-d/2 for v,d in zip(frame['transform']['translation'],node['geometry']['parameters']['size'])]
            for a,b in zip(reconstructed,cell['origin_mm']):self.assertAlmostEqual(a,b,places=12)
        self.assertEqual([x['source'] for x in s['relations']],['cell_1_0','cell_1_1','cell_0_1'])
        policy=s['studies'][0]['solver_hints']['evidence_policy']
        self.assertEqual(policy['max_delta_energy'],.005);self.assertNotIn('max_delta_s',policy)

if __name__=='__main__':unittest.main()

class InnerBoxSamplingTests(unittest.TestCase):
 def test_fixed_roster_and_axis_order(self):
  from simulation.adapters.hfss_construction.finite_dielectric_reference import inner_box_points
  p=inner_box_points(32)
  self.assertEqual(len(p),6144)
  self.assertEqual(p[0],[-.0025,-.002421875,-.0004453125])
  self.assertEqual(p[2048][1],-.0025)
  self.assertGreater(p[2049][0],p[2048][0])
  self.assertEqual(p[2049][2],p[2048][2])
  self.assertEqual(p[4096][2],-.0005)
  for n in (0,8,True,32.,128):
   with self.assertRaises(ValueError):inner_box_points(n)

def test_dense_quadrature_is_fixed_and_bounded():
 from simulation.adapters.hfss_construction.finite_dielectric_reference import inner_box_points
 for n in (48,64):
  p=inner_box_points(n)
  assert len(p)==6*n*n
  assert p[0][0]==-.0025
  assert p[-1][2]==.003

def test_volume_midpoints_stay_in_exact_cells():
 from simulation.adapters.hfss_construction.finite_dielectric_reference import pla_volume_points
 from simulation.adapters.hfss_construction.finite_dielectric_contract import build_reference
 ref=build_reference({'case':'pla_2x2_60ghz_v1','refinement':'fine'})
 for n in (8,12,16):
  points=pla_volume_points(ref,n)
  assert len(points)==4*n**3
  for ci,cell in enumerate(ref['cells']):
   for point in points[ci*n**3:(ci+1)*n**3]:
    assert all(cell['origin_mm'][a]*1e-3<point[a]<(cell['origin_mm'][a]+cell['size_mm'][a])*1e-3 for a in range(3))

def test_nested_surface_contract_is_closed():
 from simulation.adapters.hfss_construction.finite_dielectric_reference import inner_box_points
 import pytest
 for name,extent in [('B',.003),('C',.004)]:
  p=inner_box_points(64,name)
  assert len(p)==24576
  assert p[0][0]==-extent
 with pytest.raises(ValueError):inner_box_points(48,'B')
 with pytest.raises(ValueError):inner_box_points(64,'D')


def test_scalar_progress_is_real_bounded_native_work_not_heartbeat(tmp_path):
 import pytest
 from simulation.adapters.hfss_construction.supervisor import supervision_limits
 bound=supervision_limits(1)['phase_timeout_seconds'];assert bound==120
 ref=build_reference({'case':'pla_2x2_60ghz_v1','refinement':'fine_vacuum_intermediate'})
 source=lambda:{'native_unit_source_verified':True,'saved_assignment_verified':True,'fresh_roster_verified':True,'native_field_type':'TotalFields','excitation_id':SOURCE_NAME}
 class TimedCalculator(Calculator):
  def __init__(self,duration):self.now=0;self.start=0;self.duration=duration;self.events=[]
  def stage(self,label):self.start=self.now;self.events.append(('stage',label))
  def ExportToFile(self,*args):
   before=len(self.events);self.now+=self.duration
   assert len(self.events)==before # No callbacks/heartbeat inside native call.
   if self.now-self.start>bound:raise TimeoutError('phase_timeout_120_seconds')
   super().ExportToFile(*args);self.events.append(('completed',self.q+self.axis+'_'+self.part))
 calc=TimedCalculator(20)
 result=export_complex_probes(ref,calc,solution='reference_setup : LastAdaptive',destination=tmp_path/'ok',read_source=source,scalar_stage=calc.stage)
 assert result['completed'] and calc.now==240
 assert len((tmp_path/'ok/scalar-completions.jsonl').read_text().splitlines())==12
 expected=[q+a+'_'+p for q in ('E','H') for a in ('X','Y','Z') for p in ('Real','Imag')]
 assert calc.events==[event for label in expected for event in (('stage',label),('completed',label))]
 stuck=TimedCalculator(121)
 with pytest.raises(TimeoutError,match='phase_timeout_120_seconds'):
  export_complex_probes(ref,stuck,solution='reference_setup : LastAdaptive',destination=tmp_path/'stuck',read_source=source,scalar_stage=stuck.stage)
 assert stuck.events==[('stage','EX_Real')]
 assert not (tmp_path/'stuck/scalar-completions.jsonl').exists()


def test_q80_exact_roster_and_explicit_native_admission(tmp_path):
 import pytest
 from simulation.adapters.hfss_construction.finite_dielectric_reference import inner_box_points
 ref=build_reference({'case':'pla_2x2_60ghz_v1','refinement':'fine_vacuum_intermediate'})
 source=lambda:{'native_unit_source_verified':True,'saved_assignment_verified':True,'fresh_roster_verified':True,'native_field_type':'TotalFields','excitation_id':SOURCE_NAME}
 for name in ('A','B','C'):
  assert len(inner_box_points(80,name))==38400
 assert len(inner_box_points(64,'A'))==24576
 for q in (81,96,80.,True):
  with pytest.raises(ValueError):inner_box_points(q)
 for kw in ({'surface_panels':80},{'surface_panels':64,'q80_only':True,'scalar_stage':lambda _:None},{'surface_panels':80,'q80_only':True}):
  with pytest.raises(ValueError):export_complex_probes(ref,Calculator(),solution='reference_setup : LastAdaptive',destination=tmp_path/'refused',read_source=source,**kw)
  assert not (tmp_path/'refused').exists()
 phases=[]
 r=export_complex_probes(ref,Calculator(),solution='reference_setup : LastAdaptive',destination=tmp_path/'q80',read_source=source,surface_panels=80,q80_only=True,scalar_stage=phases.append)
 assert len(r['points_m'])==38400 and len(phases)==12 and r['completed']
