"""No-launch source/caller regressions for the closed physical coax family."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from simulation.adapters.hfss_adapter import HfssPyaedtAdapter, render_hfss_pyaedt_script
from simulation.adapters.hfss_construction import coax_coupling as coax, quantities
from simulation.simir import validate_simir


def fixture():
    return json.loads((Path(__file__).parent/'fixtures/coax_coupling_mesh0.json').read_text(encoding='utf-8'))


class CoaxNativeBoundaryTests(unittest.TestCase):
    def test_annulus_constructor_uses_explicit_source_radii_and_consumes_bore(self):
        source=fixture(); node=next(n for n in source['nodes'] if n['id']=='port_in')
        class Modeler(dict):
            calls=[]
            @property
            def object_names(self): return list(self)
            def create_circle(self,**kwargs):
                self.calls.append(kwargs)
                self[kwargs['name']]=SimpleNamespace(name=kwargs['name'])
                return self[kwargs['name']]
            def subtract(self,target,tool,keep_originals):
                if target not in self or tool not in self or keep_originals: return False
                del self[tool]
                return True
        modeler=Modeler(); hfss=SimpleNamespace(modeler=modeler)
        self.assertEqual(coax.create_annular_sheet(hfss,source,node).name,'port_in')
        self.assertEqual(modeler.object_names,['port_in'])
        self.assertEqual([v['radius'] for v in modeler.calls],['0.6980685914923684mm','0.2mm'])
        self.assertTrue(all(v['is_covered'] and v['orientation']=='XY' for v in modeler.calls))

    def test_closed_profile_and_generated_dispatch(self):
        source=fixture()
        self.assertEqual(validate_simir(source), [])
        assessment=HfssPyaedtAdapter().assess(source)
        self.assertTrue(assessment.compatible)
        self.assertTrue(coax.plan(source)['accepted'])
        from simulation.adapters.hfss_construction.canonical_design import validate_design, scope_for
        canonical=coax.canonical_input(source)
        self.assertEqual(validate_design(canonical,rebuild=True)['kind'],'uniform_coax')
        scope=scope_for(canonical,b'no-launch-source',Path('C:/coax-test/CanonicalDesign.aedt'))
        self.assertEqual(scope['source_scope']['design_kind'],'uniform_coax')
        self.assertEqual(max(coax.plan(source)['frequencies_hz']), 14.01e9)
        script=render_hfss_pyaedt_script()
        namespace={'__name__':'no_launch_coax_test','__file__':str(Path(__file__).resolve())}
        exec(compile(script,'<generated-coax-runner>','exec'), namespace)
        self.assertEqual(namespace['generic_native_solve_acceptance_plan'](source)['profile'],coax.PROFILE)
        self.assertTrue(namespace['inline_resource_policy_spec'](source['studies'][0])['valid'])
        missing_resource=copy.deepcopy(source)
        missing_resource['studies'][0]['solver_hints'].pop('resource_policy')
        self.assertFalse(coax.plan(missing_resource)['accepted'])
        changed_resource=copy.deepcopy(source)
        changed_resource['studies'][0]['solver_hints']['resource_policy']['requested_cores']=8
        self.assertFalse(namespace['generic_native_solve_acceptance_plan'](changed_resource)['accepted'])
        broken=copy.deepcopy(source)
        broken['excitations'][1]['power']['value']=1.
        self.assertFalse(namespace['generic_native_solve_acceptance_plan'](broken)['accepted'])
        broken=copy.deepcopy(source)
        broken['metadata']['coax_coupling']['inner_radius_mm']*=1.01
        self.assertFalse(coax.plan(broken)['accepted'])
        broken=copy.deepcopy(source)
        broken['studies'][0]['sweeps'][0]['frequencies'].pop()
        self.assertFalse(coax.plan(broken)['accepted'])
        broken=copy.deepcopy(source)
        for node in broken['nodes']:
            if node['id'].startswith('port_'):
                node['geometry']['parameters'].pop('aperture')
        self.assertFalse(coax.plan(broken)['accepted'])
        broken=copy.deepcopy(source)
        broken['studies'][0]['mesh']['local_refinements'][1]['inside_selection']=True
        self.assertFalse(coax.plan(broken)['accepted'])

    def test_actual_native_source_units_and_genuine_change_refusal(self):
        class Source:
            magnitudes=['1e3mW','0W']
            phases=['0rad','0deg']
            def GetAllSources(self): return ['P1','P2']
            def GetAllSourceModes(self): return ['1','1']
            def GetAllSourceMagnitudes(self): return self.magnitudes
            def GetAllSourcePhases(self): return self.phases
            def GetIncludePortPostProcessing(self): return True
        module=Source()
        hfss=SimpleNamespace(osolution=module,edit_sources=lambda *a,**kw:True)
        records=[dict(excitation_id=p,boundary_name=p,readback_verified=True) for p in ['P1','P2']]
        self.assertTrue(coax.source_state(hfss,records,quantities=quantities)['accepted'])
        for value in ['999mW','1V','nanW','1e-999W']:
            module.magnitudes=[value,'0W']
            with self.assertRaises(ValueError): coax.source_state(hfss,records,quantities=quantities)
        module.magnitudes=['1W','0W']
        module.phases=['1deg','0deg']
        with self.assertRaises(ValueError): coax.source_state(hfss,records,quantities=quantities)

    def test_native_geometry_uses_finite_literal_parser(self):
        source=fixture(); plan=coax.plan(source); c=plan['coupon']
        import math
        a,b,r=(c[k] for k in ['inner_radius_mm','outer_bore_radius_mm','outer_radius_mm'])
        volumes={'inner_conductor':math.pi*a*a,'outer_conductor':math.pi*(r*r-b*b),
                 'dielectric':math.pi*(b*b-a*a)}
        radii={'inner_conductor':a,'outer_conductor':r,'dielectric':b}
        objects={name:SimpleNamespace(name=name,solve_inside=None,
            bounding_box=[-radius,-radius,0.,radius,radius,1.]) for name,radius in radii.items()}
        objects.update({name:SimpleNamespace(name=name, object_type='Sheet', id=56 if z==0. else 70,
            bounding_box=[-b,-b,z,b,b,z]) for name,z in [('port_in',0.),('port_out',1.)]})
        class Editor:
            changed=None
            changed_area=None
            def GetObjectVolume(self,name):
                return self.changed if self.changed is not None else format(volumes[name],'.17e')
            def GetPropertyValue(self,tab,name,key):
                return ('true' if name=='dielectric' else 'false') if key=='Solve Inside' else '"'+plan['expected_materials'][name]+'"'
            def GetFaceIDs(self,name): return [100 if name=='port_in' else 200]
            def GetFaceArea(self,face): return self.changed_area if self.changed_area is not None else format(math.pi*(b*b-a*a),'.17e')
            def GetFaceCenter(self,face): return ['0e0','0.000', '0e0' if face==100 else '1e0']
            def GetEdgeIDsFromFace(self,face): return [face+1, face+2]
            def GetEdgePositionAtNormalizedParameter(self,edge,t):
                radius=a if edge%100==1 else b
                return [radius*math.cos(2*math.pi*t),radius*math.sin(2*math.pi*t),0. if edge<200 else 1.]
        editor=Editor(); hfss=SimpleNamespace(modeler=objects,oeditor=editor)
        self.assertTrue(coax.material_and_geometry(hfss,source,objects,quantities=quantities)['accepted'])
        for changed in ['nan','1e-999','9.99','1mm']:
            editor.changed=changed
            with self.assertRaises(ValueError): coax.material_and_geometry(hfss,source,objects,quantities=quantities)
        editor.changed=None
        for changed in ['nan','1e-999','9.99','1mm']:
            editor.changed_area=changed
            with self.assertRaises(ValueError): coax.aperture_geometry(hfss,source,objects,quantities=quantities)
        editor.changed_area=None
        def native_props(z, assigned, faces=None):
            return {'Objects':assigned,'Faces':faces,'Modes':{'Mode1':{'ModeNum':1,'UseIntLine':True,
                'CharImp':'Zpi','RenormImp':'5e1ohm','IntLine':{'Start':['200um','0mm',str(z)+'mm'],
                    'End':[str(b)+'mm','0mm',str(z)+'mm']}}}}
        hfss.boundaries=[SimpleNamespace(name=p,props=native_props(z,[n]),properties={
            'Name':p,'Type':'Wave Port','Num Modes':1,'Deembed':False,'Renorm All Modes':True,
            'Renorm Imped':'50ohm'}) for p,n,z in [('P1','port_in',0.),('P2','port_out',1.)]]
        hfss.oboundary=SimpleNamespace(GetBoundaryAssignment=lambda name:['56' if name=='P1' else '70'])
        records=[dict(excitation_id=p,boundary_name=p,readback_verified=True) for p in ['P1','P2']]
        self.assertTrue(coax.aperture_geometry(hfss,source,objects,quantities=quantities,port_records=records)['accepted'])
        hfss.boundaries[0].props=native_props(0.,[56])
        hfss.boundaries[1].props=native_props(1.,['70'])
        self.assertTrue(coax.aperture_geometry(hfss,source,objects,quantities=quantities,port_records=records)['accepted'])
        hfss.boundaries[0].props=native_props(0.,[70])
        with self.assertRaises(ValueError): coax.aperture_geometry(hfss,source,objects,quantities=quantities,port_records=records)
        hfss.boundaries[0].props=native_props(0.,[],[100])
        self.assertTrue(coax.aperture_geometry(hfss,source,objects,quantities=quantities,port_records=records)['accepted'])
        hfss.boundaries[0].props=native_props(0.,[56])
        mode=hfss.boundaries[0].props['Modes']['Mode1']
        mode['IntLine']={'GeometryPosition':[{'hasXYZ':True,'IsAttachedToEntity':True,'EntityID':edge,
            'XPosition':str(radius),'YPosition':'0','ZPosition':'0'} for edge,radius in [(101,a),(102,b)]]}
        self.assertTrue(coax.aperture_geometry(hfss,source,objects,quantities=quantities,port_records=records)['accepted'])
        for value in ['49ohm','nanohm','1e-999ohm']:
            mode['RenormImp']=value
            with self.assertRaises(ValueError): coax.aperture_geometry(hfss,source,objects,quantities=quantities,port_records=records)
        mode['RenormImp']='50ohm'
        mode['IntLine']['GeometryPosition'][0]['XPosition']='.201'
        with self.assertRaises(ValueError): coax.aperture_geometry(hfss,source,objects,quantities=quantities,port_records=records)
        hfss.boundaries[0].props=native_props(0.,['dielectric'])
        with self.assertRaises(ValueError): coax.aperture_geometry(hfss,source,objects,quantities=quantities,port_records=records)


if __name__=='__main__': unittest.main()
