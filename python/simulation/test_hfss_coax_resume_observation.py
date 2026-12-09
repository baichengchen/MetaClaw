"""Complete synthetic native-getter path; no old receipts, native solve or evidence."""
from pathlib import Path
from types import SimpleNamespace
import math
import tempfile
import pytest
from simulation.test_hfss_coax_resume import records
from simulation.adapters.hfss_construction import coax_resume as resume,coax_coupling as coax,quantities
from simulation.adapters.hfss_construction.backend import load_backend


def native_project_text(simir,backend,ids):
    """Native-format setup/mesh fixture, deliberately independent of parser calls."""
    def literal(v):
        if type(v)is bool:return str(v).lower()
        if isinstance(v,str):return "'"+v+"'"
        return str(v)
    rows=["$begin 'AnsoftProject'","$begin 'HFSSModel'","$begin 'AnalysisSetup'","$begin 'SolveSetups'"]
    record=resume.expected_setup_records(simir,backend)[0]
    rows.append("$begin 'coax_full_network'")
    for k,v in {'Frequency':record['frequency_expression'],**record['setup_policy']['expected_props']}.items():rows.append(k+'='+literal(v))
    rows.append("$begin 'Sweeps'")
    for spec in record['frequency_sweeps']:
        fs=spec['frequencies_hz'];interp=spec['sweep_type']=='Interpolating'
        rows.extend(["$begin '"+spec['name']+"'",'Type='+literal(spec['sweep_type']),'IsEnabled=true',
            'SaveFields='+literal(spec['save_fields']),'SaveRadFields=false',
            'RangeType='+literal('LinearStep'if interp else'SinglePoints'),
            'RangeStart='+literal(str(fs[0])+'Hz'),'RangeEnd='+literal(str(fs[1]if interp else fs[0])+'Hz')])
        if interp:rows.extend(['RangeStep='+literal(str(fs[1]-fs[0])+'Hz'),'InterpTolerance=0.1','InterpMaxSolns=16'])
        else:rows.append('SaveSingleField=false')
        rows.append("$begin 'SweepRanges'")
        for index in range(1,len(fs)-1 if interp else len(fs)):
            rows.extend(["$begin 'Subrange'",'RangeType='+literal('LinearStep'if interp else'SinglePoints'),
                'RangeStart='+literal(str(fs[index])+'Hz'),'RangeEnd='+literal(str(fs[index+1]if interp else fs[index])+'Hz')])
            if interp:rows.append('RangeStep='+literal(str(fs[index+1]-fs[index])+'Hz'))
            else:rows.append('SaveSingleField=false')
            rows.append("$end 'Subrange'")
        rows.extend(["$end 'SweepRanges'","$end '"+spec['name']+"'"])
    rows.extend(["$end 'Sweeps'","$end 'coax_full_network'","$end 'SolveSetups'","$end 'AnalysisSetup'","$begin 'MeshSetup'","$begin 'MeshOperations'"])
    for spec in backend.mesh_refinement_specs(simir['studies'][0],simir,'mm'):
        rows.extend(["$begin '"+spec['name']+"'","Type='LengthBased'",'Enabled=true','RefineInside=false','RestrictElem=false','NumMaxElem=1000',
            'RestrictLength=true','MaxLength='+literal(spec['maximum_length_expr']),f"Objects({ids[spec['target_node']]})","$end '"+spec['name']+"'"])
    rows.extend(["$end 'MeshOperations'","$end 'MeshSetup'","$end 'HFSSModel'","$end 'AnsoftProject'"])
    return '\n'.join(rows)+'\n'


def exercise_full_observation_consumer(consumer=None):
    root=Path(__file__).parents[2]/'tmp';root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='coax-observer-whole-',dir=root)as directory:
        folder=Path(directory);old=folder/'old';new=folder/'new';old.mkdir();new.mkdir()
        source=records()[0];h=load_backend();plan=coax.plan(source);c=plan['coupon']
        a,b,r,L=(c[k]for k in ['inner_radius_mm','outer_bore_radius_mm','outer_radius_mm','length_mm'])
        ids=dict(outer_conductor=6,dielectric=26,inner_conductor=46,port_in=56,port_out=70)
        state=SimpleNamespace(area_scale=1.,sigma='58000000',epsilon='2.25',p2='0W',wrong_boundary=False,
            missing_property=False,wrong_mesh=False,missing_sweep=False,wrong_inside=False,wrong_modes=False)
        calls=[]
        class Object:
            def __init__(self,name,radius,z=None):
                self.name=name;self.id=ids[name];self.object_type='Sheet'if z is not None else'Solid'
                self.bounding_box=[-radius,-radius,0. if z is None else z,radius,radius,L if z is None else z]
            @property
            def solve_inside(self):return self.name=='dielectric'
            @solve_inside.setter
            def solve_inside(self,value):raise AssertionError('Observe must never assign SolveInside')
        class Modeler(dict):
            @property
            def object_names(self):return list(self)
        modeler=Modeler({n:Object(n,rad)for n,rad in [('outer_conductor',r),('dielectric',b),('inner_conductor',a)]})
        modeler.update({n:Object(n,b,z)for n,z in [('port_in',0.),('port_out',L)]})
        specs=h.mesh_refinement_specs(source['studies'][0],source,'mm');by_mesh={row['name']:row['target_node']for row in specs}
        class Native:
            def GetPath(self):calls.append('project_path');return str(new)
            def GetName(self):return 'CanonicalDesign'
            def GetDesigns(self):return [self]
            def GetDesignType(self):return 'HFSS'
            def SetActiveEditor(self,name):return self
            def GetDefinitionManager(self):return self
            def GetManager(self,name):assert name=='Material';return self
            def GetData(self,name):
                calls.append('material_GetData')
                sigma=state.sigma if name==plan['expected_materials']['inner_conductor']else'0'
                epsilon=state.epsilon if name==plan['expected_materials']['dielectric']else'1'
                values=dict(permittivity=epsilon,permeability='1',conductivity=sigma,dielectric_loss_tangent='0')
                if state.missing_property:values.pop('conductivity')
                return ['NAME:'+name]+[token for k,v in values.items()for token in[k+':=',v]]
            def GetObjectIDByName(self,name):return ids[name]
            def GetFaceIDs(self,name):return [100 if name=='port_in'else 200]
            def GetFaceArea(self,face):calls.append('area');return str(math.pi*(b*b-a*a)*state.area_scale)
            def GetFaceCenter(self,face):return ['0','0','0'if face==100 else str(L)]
            def GetEdgeIDsFromFace(self,face):return [face+1,face+2]
            def GetEdgePositionAtNormalizedParameter(self,edge,t):
                radius=a if edge%100==1 else b
                return [radius*math.cos(2*math.pi*t),radius*math.sin(2*math.pi*t),0. if edge<200 else L]
            def GetObjectVolume(self,name):return str({'inner_conductor':math.pi*a*a*L,'outer_conductor':math.pi*(r*r-b*b)*L,'dielectric':math.pi*(b*b-a*a)*L}[name])
            def GetPropertyValue(self,tab,name,key):
                calls.append('material_assignment')
                if key=='Solve Inside':return 'true'if name=='dielectric'or state.wrong_inside else'false'
                return '"'+plan['expected_materials'][name]+'"'
            def GetBoundaryAssignment(self,name):calls.append('boundary');return [str(70 if state.wrong_boundary else 56)]if name=='P1'else['70']
            def GetBoundaries(self):return []
            def GetExcitations(self):return ['P1:1','Wave Port','P2:1','Wave Port']
            def GetSetups(self):return ['coax_full_network']
            def GetSweeps(self,setup):calls.append('sweep_roster');return ['ObservationFields']if state.missing_sweep else['ObservationFields','AllHarmonics']
            def GetOperationNames(self,kind):return list(by_mesh)
            def GetMeshOpAssignment(self,name):calls.append('mesh_assignment');return [56 if state.wrong_mesh else ids[by_mesh[name]]]
            def GetAllSources(self):return ['P1','P2']
            def GetAllSourceModes(self):return [1,1]
            def GetAllSourceMagnitudes(self):calls.append('source_power');return ['1000mW',state.p2]
            def GetAllSourcePhases(self):return ['0deg','0deg']
            def GetIncludePortPostProcessing(self):return True
            def GetModule(self,name):return self
            def GetAvailableSolutions(self,category):calls.append('solution_context');return ['coax_full_network : LastAdaptive','coax_full_network : ObservationFields']
            def __getattr__(self,name):raise AssertionError('Unexpected mutation/native operation '+name)
        native=Native();modeler.oeditor=native
        class App:
            oproject=native;odesign=native;oeditor=native;oboundary=native;osolution=native
            results_directory=str(new/'CanonicalDesign.aedtresults')
            def analyze_setup(self,name=None,revert_to_initial_mesh=False):raise AssertionError('Observe must not Analyze')
            def __getattr__(self,name):raise AssertionError('Unexpected mutation/native operation '+name)
        app=App();app.modeler=modeler
        def boundaries():return [SimpleNamespace(name=p,props={'Objects':[n],'Faces':[],
            'Modes':{'Mode1':{'ModeNum':1,'UseIntLine':True,'CharImp':'Zpi','RenormImp':'50ohm',
                'IntLine':{'Start':[str(a)+'mm','0mm',str(z)+'mm'],'End':[str(b)+'mm','0mm',str(z)+'mm']}}}},
            properties={'Name':p,'Type':'Wave Port','Num Modes':2 if state.wrong_modes else 1,'Deembed':False,'Renorm All Modes':True,'Renorm Imped':'50ohm'})
            for p,n,z in [('P1','port_in',0.),('P2','port_out',L)]]
        app.boundaries=boundaries()
        class Backend:
            native_quantities=quantities
            sha256_file=staticmethod(lambda p:'synthetic-no-hash')
            def __getattr__(self,name):return getattr(h,name)
        backend=Backend();project=new/'CanonicalDesign.aedt';text=native_project_text(source,backend,ids);project.write_text(text)
        proof=dict(original_project_path=str(old/project.name),original_native_run_id='synthetic-old-run')
        pending=[dict(excitation_id=p,boundary_name=p,readback_verified=False)for p in ['P1','P2']]
        object_map={key:[key]for key in ids}
        with pytest.raises(ValueError):coax.aperture_geometry(app,source,object_map,quantities=quantities,port_records=pending)
        observed=coax.aperture_geometry(app,source,object_map,quantities=quantities,port_records=pending,observing_existing_ports=True)
        assert observed['accepted'] and all(p['readback_verified'] is False for p in pending)
        result=resume.observe_existing(app,source,project,proof,backend)
        assert result['accepted'] and result['observation_only'] and not result['original_construction_report_fabricated']
        assert result['observed_native_constitutive']['verified'] and all(r['readback_verified']for r in result['port_excitations'])
        assert {'area','boundary','material_GetData','material_assignment','source_power','sweep_roster','mesh_assignment','solution_context'}<=set(calls)
        assert resume.observe_scalar_materials(app,source,backend)['verified'] # fresh-reopen constitutive path, no oldreceipt
        # The completed-resume export uses the same entire fresh getter path,
        # starting with no invented old construction or verified-port receipt.
        from simulation.adapters.hfss_construction import coax_resumed_recovery
        from copy import deepcopy
        export=deepcopy(source);export['metadata']['coax_coupling'].pop('retained_resume')
        export['metadata']['coax_coupling']['retained_export']=dict(action=coax_resumed_recovery.ACTION,
            source_run_root='C:/synthetic-completed',original_native_run_id='synthetic-completed',host_reconciliation_receipt='C:/synthetic-restoration.json')
        copied=dict(coax_retained_source_proof=proof,retained_copy_lineage=dict(create_only_copy_observed=True))
        observed=coax_resumed_recovery.observe_existing(app,export,project,copied,backend)
        assert observed['schema']=='metaclaw.coax-observed-completed-resume/1'and observed['observation_only']
        assert observed['observed_native_constitutive']['verified']and not observed['native_setup_modified']
        if consumer is not None:
            consumer(app,source,project,proof,backend,ids,calls)
        for key,bad,good in [('area_scale',1.01,1.),('sigma','57000000','58000000'),('epsilon','2.24','2.25'),
            ('p2','1mW','0W'),('wrong_boundary',True,False),('missing_property',True,False),
            ('wrong_mesh',True,False),('missing_sweep',True,False),('wrong_inside',True,False),('wrong_modes',True,False)]:
            setattr(state,key,bad);app.boundaries=boundaries()
            with pytest.raises((ValueError,RuntimeError)):resume.observe_existing(app,source,project,proof,backend)
            setattr(state,key,good);app.boundaries=boundaries()
        for literal in ['nan','1e-999']:
            state.sigma=literal
            with pytest.raises((ValueError,RuntimeError)):resume.observe_existing(app,source,project,proof,backend)
        state.sigma='58000000'
        project.write_text(text.replace('MaxDeltaS=1e-05','MaxDeltaS=0.001'))
        with pytest.raises((ValueError,RuntimeError)):resume.observe_existing(app,source,project,proof,backend)


def test_full_observation_dispatch_uses_actual_getters_without_old_verified_records():
    exercise_full_observation_consumer()
