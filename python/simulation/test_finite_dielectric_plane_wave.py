import copy
import unittest
from simulation.simir.finite_dielectric_plane_wave import build_reference,validate_reference,PITCH_MM,REFINEMENTS

class ReferenceTests(unittest.TestCase):
    def reference(self): return build_reference({'case':'pla_2x2_60ghz_v1','refinement':'coarse'})
    def test_all_refinements_preserve_physics(self):
        base=self.reference()
        for refinement in REFINEMENTS:
            case=build_reference({'case':'pla_2x2_60ghz_v1','refinement':refinement})
            self.assertTrue(validate_reference(case))
            for key in ('cells','material','source','output','frequency_hz'):
                self.assertEqual(base[key],case[key])
    def test_cells_tile_without_gaps(self):
        c=self.reference()['cells']
        self.assertEqual([x['size_mm'][2] for x in c],[1,1.5,2,2.5])
        self.assertEqual(c[0]['origin_mm'][0]+PITCH_MM,c[1]['origin_mm'][0])
        self.assertEqual(c[0]['origin_mm'][1]+PITCH_MM,c[2]['origin_mm'][1])
    def test_altered_source_geometry_material_rejected(self):
        for key,path,value in [('cells',(0,'size_mm',2),3.),('material',('epsilon_r',),2.75),('source',('phase_origin_mm',2),1.)]:
            case=self.reference(); obj=case[key]
            for item in path[:-1]:obj=obj[item]
            obj[path[-1]]=value
            with self.assertRaises(ValueError):validate_reference(case)
    def test_no_native_authority(self):
        case=self.reference()
        for field in ('native_admitted','launch_permitted','solve_performed'):
            self.assertFalse(case['execution'][field])
            changed=copy.deepcopy(case);changed['execution'][field]=True
            with self.assertRaises(ValueError):validate_reference(changed)
    def test_unknown_requests_and_extra_fields_fail_closed(self):
        for request in ({},{'case':'other','refinement':'coarse'},{'case':'pla_2x2_60ghz_v1','refinement':'coarse','solve':True}):
            with self.assertRaises(ValueError):build_reference(request)
    def test_nan_bool_and_added_fields_rejected(self):
        for mutate in (lambda c:c['material'].update(epsilon_r=float('nan')),lambda c:c['material'].update(mu_r=True),lambda c:c.update(allow_launch=True)):
            case=self.reference();mutate(case)
            with self.assertRaises(ValueError):validate_reference(case)

if __name__=='__main__':unittest.main()

def test_coarse_exterior_control_changes_only_domain_and_label():
    from simulation.adapters.hfss_construction.finite_dielectric_contract import build_reference
    a=build_reference({'case':'pla_2x2_60ghz_v1','refinement':'coarse'})
    b=build_reference({'case':'pla_2x2_60ghz_v1','refinement':'coarse_exterior'})
    for key in ('cells','material','source','mesh','output','convergence_gate'):
        assert a[key]==b[key]
    assert b['boundary']['clearance_mm']==7.5
    assert b['mesh']['max_cell_edge_mm']==.2
