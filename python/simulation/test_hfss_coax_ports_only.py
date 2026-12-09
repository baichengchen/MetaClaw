"""No-launch profile, native-readback and unit regressions; no physics evidence."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import subprocess
import sys
import pytest

from simulation.adapters.hfss_construction import coax_coupling as coax
from simulation.adapters.hfss_construction import coax_ports_only as ports
from simulation.adapters.hfss_construction import coax_ports_resources as resources
from simulation.adapters.hfss_construction import quantities
from simulation.adapters.hfss_construction.backend import load_backend
from simulation.adapters.hfss_construction.canonical_design import validate_design,discrete_source_contract
from simulation.adapters.hfss_construction.setups import construction_policy_spec,_property_matches,verify_saved_setups
from simulation.simir import validate_simir
from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script


def source():
    template=json.loads((Path(__file__).parent/'fixtures/coax_coupling_dual_mesh0.json').read_text())
    return ports.source_input(template)


def profile():
    # Native vendor flat formatting with a synthetic ports-only phase roster.
    # This proves only parser refusal/admission behavior, never native execution.
    raw=(Path(__file__).parent/'tests/fixtures/canonical-design/v242-manual-discrete9.prof').read_text()
    head=raw.split('  Adaptive Meshing',1)[0].replace('study_design','coax_ports_only')
    tail='''  Solution Process   Elapsed Time: 00:00:08, ComEngine Memory: 111 M
    Stop Time: fixture, Status: Normal Completion
'''
    return (head+tail).encode('latin-1')


def assess(raw=None):
    contract=resources.from_study(source()['studies'][0],excitation_count=6)
    return load_backend().assess_fresh_canary_resource_profile(profile() if raw is None else raw,
        expected_project='CanonicalDesign',expected_design='HFSSDesign1',expected_setup='coax_ports_only',
        expected_frequency='14010MHz',minimum_adaptive_passes=0,discrete_profile_contract=contract)


def test_closed_source_does_not_rewrite_legacy_geometry_or_claim_3d():
    s=source()
    assert not validate_simir(s)
    assert validate_design(s,rebuild=True)['kind']=='uniform_coax'
    p=coax.plan(s)
    assert p['accepted'] and p['profile']==ports.PROFILE
    assert not p['full_3d_solve'] and not p['physical_qualified']
    assert s['studies'][0]['sweeps']==[] and s['studies'][0]['outputs']==[ports.output_spec()]
    h=load_backend()
    assert h.generic_native_solve_acceptance_plan(s)['accepted']
    assert h.generic_native_solve_acceptance_plan(s)['profile']==ports.PROFILE
    assert construction_policy_spec(s['studies'][0],h)['props']=={'SolveType':'PortsOnly','IsEnabled':True,'PortAccuracy':.5}
    for key,value in [('PortsOnly',True),('PortAccuracy','.5000000000000000')]:
        assert _property_matches(key,value,True if key=='PortsOnly' else .5)
    assert not _property_matches('PortAccuracy','0.6',.5)
    changed=deepcopy(s);changed['excitations'][0]['waveform']['modes']=2
    assert not coax.plan(changed)['accepted']


def test_independent_accuracy_profiles_omit_3d_local_refinements():
    template=json.loads((Path(__file__).parent/'fixtures/coax_coupling_dual_mesh0.json').read_text())
    for accuracy in [.5,.25,.05,.025]:
        s=ports.source_input(template,port_accuracy_percent=accuracy)
        assert not validate_simir(s)
        assert coax.plan(s)['accepted']
        assert s['studies'][0]['mesh']=={'resolution':'adaptive','local_refinements':[]}
        assert ports.setup_policy(s['studies'][0])['props']=={'SolveType':'PortsOnly','IsEnabled':True,'PortAccuracy':accuracy}
        contract=resources.from_study(s['studies'][0],excitation_count=6)
        assert contract['port_accuracy_percent']==accuracy
        assert resources.assess(profile(),expected_project='CanonicalDesign',expected_design='HFSSDesign1',
            expected_setup='coax_ports_only',expected_frequency='14.01GHz',contract=contract)['accepted']
        assert _property_matches('PortAccuracy',str(accuracy)+'000000000',accuracy)
        assert not _property_matches('PortAccuracy',str(accuracy*2),accuracy)
    with pytest.raises(ValueError):ports.source_input(template,port_accuracy_percent=.1)
    from metaclaw_core import native_ports_only
    from metaclaw_solvers.aedt_templates import ports_only_reference
    assert ports.native_contract().properties is native_ports_only.properties
    assert ports_only_reference._drop_cached_legacy_controls is native_ports_only.drop_cached_legacy_controls
    assert ports_only_reference._native_ports_only is native_ports_only.native_ports_only
    retired=deepcopy(s)
    retired['metadata']['coax_coupling']['numerical_policy']['kind']='annular_three_mode_ports_only_v1'
    assert not coax.plan(retired)['accepted']
    changed=deepcopy(s);changed['studies'][0]['sweeps']=[{'name':'unwanted'}]
    assert not coax.plan(changed)['accepted']
    changed=deepcopy(s);changed['nodes'][0]['geometry']['parameters']['radius']*=1.1
    assert not coax.plan(changed)['accepted']


def test_six_mode_registry_and_resource_context_have_no_incident_power_assignment():
    raw=[x for port in ['P1','P2'] for mode in [1,2,3] for x in [f'{port}:{mode}','Wave Port']]
    hfss=SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda name:SimpleNamespace(GetExcitations=lambda:raw)))
    records=[{'readback_verified':True},{'readback_verified':True}]
    state=ports.source_registry(hfss,records)
    assert not state['incident_power_assignment_applied']
    assert discrete_source_contract(source()['studies'][0],state,source())['schema']==resources.SCHEMA
    raw.pop();raw.pop()
    with pytest.raises(ValueError,match='registry'):ports.source_registry(hfss,records)


@pytest.mark.parametrize('minimum',[1000,4000,16000])
def test_explicit_triangle_family_has_closed_counts_and_preserves_physics(minimum,tmp_path):
    template=json.loads((Path(__file__).parent/'fixtures/coax_coupling_dual_mesh0.json').read_text())
    legacy=ports.source_input(template,port_accuracy_percent=.025)
    s=ports.source_input(template,port_accuracy_percent=.025,triangle_minimum=minimum)
    assert not validate_simir(s)
    assert s['nodes']==legacy['nodes'] and s['excitations']==legacy['excitations']
    assert s['studies'][0]['mesh']==legacy['studies'][0]['mesh']
    assert coax.plan(s)['accepted'] and coax.plan(s)['profile']==ports.TRIANGLE_PROFILE
    p=ports.setup_policy(s['studies'][0])
    expected={**ports.setup_policy(legacy['studies'][0])['props'],
        'SetPortMinMaxTri':True,'PortMinTri':minimum,'PortMaxTri':4*minimum}
    assert p['props']==expected
    c=resources.from_study(s['studies'][0],excitation_count=6)
    assert ports.admitted_resource_setup(c,expected)
    raw=profile().replace(b'  Solution Process   Elapsed',
        f'  Matrix Assembly  00:00:01 00:00:01 10 M Tetrahedra: 2014, P1 Triangles: {minimum}, P2 Triangles: {minimum+1}\n'.encode()+b'  Solution Process   Elapsed')
    assessed=resources.assess(raw,expected_project='CanonicalDesign',expected_design='HFSSDesign1',
        expected_setup='coax_ports_only',expected_frequency='14.01GHz',contract=c)['accepted']
    assert assessed
    wrong=deepcopy(c);wrong['triangle_refinement']['maximum']+=1
    assert not ports.admitted_resource_setup(wrong,expected)
    for key,value in [('PortMinTri',float(minimum)),('PortMaxTri',str(4*minimum)),('SetPortMinMaxTri',1)]:
        malformed=deepcopy(expected);malformed[key]=value
        assert not ports.admitted_resource_setup(c,malformed)
    malformed=deepcopy(c);malformed['tasks']=True
    assert not ports.admitted_resource_setup(malformed,expected)
    # This is the real native solve dispatch, fenced before Desktop operations.
    with pytest.raises(RuntimeError,match='Desktop registry readback surface'):
        load_backend().solve_setup_with_resource_contract(SimpleNamespace(),SimpleNamespace(),
            resource_contract={'accepted':True,'request':{'tasks':1,'cores':4,'gpus':0,
                'analyze_gpus_argument':None,'use_auto_settings':False,'blocking':True}},
            host_dso_transaction={'accepted':True,'launch_permitted_by_prelaunch_authority':True,
                'host_terminal_required_after_release':True},evidence_policy=p,evidence_dir=tmp_path,
            run_id='triangle-no-native-dispatch',bound_input_manifest_sha256='',runner_sha256='',
            discrete_profile_contract=c)
    # Exercise the serialized native getter used before Analyze and again on
    # the fresh reopened project. This fixture is structural evidence only.
    prefix="$begin 'AnsoftProject'\n$begin 'HFSSModel'\n$begin 'AnalysisSetup'\n$begin 'SolveSetups'\n$begin 'coax_ports_only'\n"
    suffix="$end 'coax_ports_only'\n$end 'SolveSetups'\n$end 'AnalysisSetup'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n"
    raw=prefix+"Frequency='14010MHz'\nSolveType='PortsOnly'\nIsEnabled=true\nPortAccuracy=.025000000\nSetPortMinMaxTri=true\n"+f'PortMinTri={minimum}.000\nPortMaxTri={4*minimum}e0\n'+suffix
    path=tmp_path/'native.aedt';path.write_text(raw)
    record={'setup':'coax_ports_only','frequency_expression':'14.01GHz','setup_policy':{'expected_props':expected},'frequency_sweeps':[]}
    assert verify_saved_setups(path,[record])['verified']
    for bad in [str(minimum+1),str(minimum)+'.00001','nan','inf','1e-9999','1000Hz','true']:
        path.write_text(raw.replace(f'PortMinTri={minimum}.000',f'PortMinTri={bad}'))
        with pytest.raises(RuntimeError,match='property mismatch'):verify_saved_setups(path,[record])
    for bad in [True,1000.,999,2000]:
        with pytest.raises(ValueError):ports.source_input(template,port_accuracy_percent=.025,triangle_minimum=bad)
    with pytest.raises(ValueError):ports.source_input(template,port_accuracy_percent=.05,triangle_minimum=minimum)
    assert 'SetPortMinMaxTri' not in ports.setup_policy(legacy['studies'][0])['props']


def test_actual_port_count_proof_rejects_unproven_or_partial_refinement():
    a=resources.triangle_statistics(['Matrix Assembly P1 Triangles: 473, P2 Triangles: 468'])
    b=resources.triangle_statistics(['Matrix Assembly P1 Triangles: 1000, P2 Triangles: 1001'])
    assert resources.distinct_triangle_refinement(a,b)['distinct_spatial_refinement_established']
    assert not resources.distinct_triangle_refinement(a,a)['distinct_spatial_refinement_established']
    assert not resources.distinct_triangle_refinement(a,resources.triangle_statistics([]))['distinct_spatial_refinement_established']
    partial=resources.triangle_statistics(['Matrix Assembly P1 Triangles: 1000, P2 Triangles: 468'])
    assert not resources.distinct_triangle_refinement(a,partial)['distinct_spatial_refinement_established']
    for line in ['P1 Triangles: 1000','P1 Triangles: 1, P1 Triangles: 2',
                 'P1 Triangles: 1, P2 Triangles: 2, P3 Triangles: 3','P1 Triangles: 0, P2 Triangles: 2',
                 'P1 Triangles: 1000.5, P2 Triangles: 1001','P1 Triangles: nan, P2 Triangles: 1001',
                 'P1 Triangles: 1e-9999, P2 Triangles: 1001']:
        with pytest.raises(ValueError):resources.triangle_statistics([line])


@pytest.mark.parametrize('minimum',[None,1000,4000,16000])
def test_actual_aperture_readback_uses_typed_three_mode_profile(minimum):
    template=json.loads((Path(__file__).parent/'fixtures/coax_coupling_dual_mesh0.json').read_text())
    s=ports.source_input(template,port_accuracy_percent=.025,triangle_minimum=minimum)
    c=coax.plan(s)['coupon'];a=c['inner_radius_mm'];b=c['outer_bore_radius_mm']
    objects={name:SimpleNamespace(name=name,id=56 if z==0 else 70,object_type='Sheet',bounding_box=[-b,-b,z,b,b,z])
        for name,z in [('port_in',0.),('port_out',1.)]}
    class Editor:
        def GetFaceIDs(self,name):return [100 if name=='port_in' else 200]
        def GetFaceArea(self,face):return math.pi*(b*b-a*a)
        def GetFaceCenter(self,face):return [0.,0.,0. if face==100 else 1.]
        def GetEdgeIDsFromFace(self,face):return [face+1,face+2]
        def GetEdgePositionAtNormalizedParameter(self,edge,t):
            radius=a if edge%100==1 else b
            return [radius*math.cos(2*math.pi*t),radius*math.sin(2*math.pi*t),0. if edge<200 else 1.]
    boundaries=[]
    for port,name,z in [('P1','port_in',0.),('P2','port_out',1.)]:
        modes={f'Mode{i}':{'ModeNum':i,'UseIntLine':i==1,'CharImp':'Zpi','RenormImp':'50ohm'} for i in [1,2,3]}
        modes['Mode1']['IntLine']={'Start':[str(a)+'mm','0mm',str(z)+'mm'],'End':[str(b)+'mm','0mm',str(z)+'mm']}
        boundaries.append(SimpleNamespace(name=port,props={'Objects':[name],'Modes':modes},properties={
            'Name':port,'Type':'Wave Port','Num Modes':3,'Deembed':False,'Renorm All Modes':True,'Renorm Imped':'50ohm'}))
    hfss=SimpleNamespace(modeler=objects,oeditor=Editor(),boundaries=boundaries,
        oboundary=SimpleNamespace(GetBoundaryAssignment=lambda p:['56' if p=='P1' else '70']))
    records=[{'excitation_id':p,'boundary_name':p,'readback_verified':True} for p in ['P1','P2']]
    assert coax.aperture_geometry(hfss,s,objects,quantities=quantities,port_records=records)['accepted']
    boundaries[0].properties['Num Modes']=1
    with pytest.raises(ValueError,match='mode/renormalization'):coax.aperture_geometry(hfss,s,objects,quantities=quantities,port_records=records)
    boundaries[0].properties['Num Modes']=3
    boundaries[0].props['Modes']['Mode3']['UseIntLine']=True
    with pytest.raises(ValueError,match='artificial voltage line'):coax.aperture_geometry(hfss,s,objects,quantities=quantities,port_records=records)


@pytest.mark.parametrize('accuracy',[.5,.25,.05,.025])
def test_actual_solve_dispatch_uses_shared_accuracy_roster_before_native_actions(tmp_path,accuracy):
    template=json.loads((Path(__file__).parent/'fixtures/coax_coupling_dual_mesh0.json').read_text())
    study=ports.source_input(template,port_accuracy_percent=accuracy)['studies'][0]
    contract=resources.from_study(study,excitation_count=6)
    # Reach the next independent native-surface guard without a Desktop or any
    # Analyze surface. A source/plan-only test missed the former duplicated
    # .5/.25 runtime roster and allowed a licensed pre-solve failure.
    with pytest.raises(RuntimeError,match='Desktop registry readback surface'):
        load_backend().solve_setup_with_resource_contract(
            SimpleNamespace(),SimpleNamespace(),
            resource_contract={'accepted':True,'request':{'tasks':1,'cores':4,'gpus':0,
                'analyze_gpus_argument':None,'use_auto_settings':False,'blocking':True}},
            host_dso_transaction={'accepted':True,'launch_permitted_by_prelaunch_authority':True,
                'host_terminal_required_after_release':True},
            evidence_policy=ports.setup_policy(study),evidence_dir=tmp_path,
            run_id='no-native-dispatch-regression',bound_input_manifest_sha256='',runner_sha256='',
            discrete_profile_contract=contract)


@pytest.mark.parametrize('real,imag,unit,expected',[
    ('1e-2','440','Np/m',[.01,440.]),('0.00001','0.44','per_mm',[.01,440.]),
    ('1.0000000000000000e-2','4.4e2','',[.01,440.]),('2rad/m','0rad/m','rad/m',[2.,0.])])
def test_gamma_si_shared_unit_and_storage_contract(real,imag,unit,expected):
    assert ports.gamma_si(real,imag,unit,storage_context=ports.GAMMA_SI_STORAGE)==expected
    assert quantities.parse_quantity('2Np/mm',dimension='inverse_length')[3]==1000.


@pytest.mark.parametrize('real,imag,unit,context',[
    ('nan','1','Np/m',ports.GAMMA_SI_STORAGE),('inf','1','per_meter',ports.GAMMA_SI_STORAGE),
    ('1e-9999','1','Np/m',ports.GAMMA_SI_STORAGE),('1','1','Hz',ports.GAMMA_SI_STORAGE),
    ('1Np/m','1Np/m','Hz',ports.GAMMA_SI_STORAGE),
    ('1','1','','unknown'),('1e309','1','Np/m',ports.GAMMA_SI_STORAGE)])
def test_gamma_refuses_nonfinite_underflow_unknown_units_or_unbound_si(real,imag,unit,context):
    with pytest.raises(ValueError):ports.gamma_si(real,imag,unit,storage_context=context)


def test_2d_resource_proof_never_substitutes_3d_or_configuration_for_convergence():
    result=assess()
    assert result['accepted'],result['errors']
    assert result['observed']['native_2d_process_completion_verified']
    assert not result['native_2d_convergence_verified']
    assert resources.convergence({'profile':result},[])['accepted'] is False
    for old,new in [(b'Tasks: 1, Cores: 4',b'Tasks: 1, Cores: 8'),
                    (b'Type: Manual',b'Type: Automatic'),(b'Port Adapt',b'Port Removed'),
                    (b'Status: Normal Completion',b'Status: Aborted')]:
        assert not assess(profile().replace(old,new))['accepted']
    injected=profile().replace(b'  Solution Process   Elapsed',b'  Matrix Solve  00:00:01 Cores:4\n  Solution Process   Elapsed')
    assert not assess(injected)['accepted']


def test_actual_gamma_export_discovers_context_keeps_raw_units_and_exact_modes():
    s=source()
    data=SimpleNamespace(expressions=ports.EXPRESSIONS,primary_sweep='Freq',primary_sweep_values=[14.01],units_sweeps={'Freq':'GHz'},
        units_data={e:'Np/m' for e in ports.EXPRESSIONS})
    def expression_data(e,*,formula,convert_to_SI):
        assert convert_to_SI is False
        value=(.01 if e.endswith(':1)') else 1000.) if formula=='real' else (440. if e.endswith(':1)') else .01)
        return data.primary_sweep_values,[value]
    data.get_expression_data=expression_data
    calls=[]
    post=SimpleNamespace(available_report_quantities=lambda **kwargs:ports.EXPRESSIONS,
        get_solution_data_per_variation=lambda **kwargs:calls.append(kwargs) or data)
    contexts=['coax_ports_only : PortOnly']
    report=SimpleNamespace(GetAvailableSolutions=lambda category:contexts if category=='Modal Solution Data' else [])
    hfss=SimpleNamespace(existing_analysis_sweeps=['coax_ports_only : LastAdaptive'],post=post,
        odesign=SimpleNamespace(GetModule=lambda name:report))
    scratch=Path(__file__).parents[2]/'tmp';scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='coax-port-reader-',dir=scratch) as root:
        result=ports.export_gamma(hfss,s,'coax_ports_only',Path(root)/'native.json',binding={'test':'binding'},geometry={'test':'geometry'},provenance={'test':'provenance'})
        saved=json.loads(Path(result['spectrum_path']).read_text())
        assert len(saved['modes'])==6 and saved['unit_context']=='alpha:Np/m;beta:rad/m;time:+jwt'
        assert calls[0]['setup_sweep_name']=='coax_ports_only : PortOnly'
        assert json.loads(Path(result['raw_path']).read_text())['native'][0]['unit']=='Np/m'
        data.units_data={e:'Hz' for e in ports.EXPRESSIONS}
        with pytest.raises(ValueError,match='unit metadata'):
            ports.export_gamma(hfss,s,'coax_ports_only',Path(root)/'wrong-units.json',binding={},geometry={},provenance={})
        assert not (Path(root)/'wrong-units.json').exists()
        assert json.loads((Path(root)/'wrong-units-raw.json').read_text())['native'][0]['unit']=='Hz'
        data.units_data={e:'Np/m' for e in ports.EXPRESSIONS}
        data.primary_sweep_values=[14.02]
        with pytest.raises(ValueError,match='frequency'):
            ports.export_gamma(hfss,s,'coax_ports_only',Path(root)/'wrong-frequency.json',binding={},geometry={},provenance={})
        assert json.loads((Path(root)/'wrong-frequency-raw.json').read_text())['frequency_values']==[14.02]
        contexts.clear()
        with pytest.raises(ValueError,match='solved context'):
            ports.export_gamma(hfss,s,'coax_ports_only',Path(root)/'absent.json',binding={},geometry={},provenance={})
        assert json.loads((Path(root)/'absent-contexts.json').read_text())['no_cached_default_adaptive_context_used']


def test_reader_preflight_checks_actual_pinned_classes_without_native_calls():
    actual=ports.reader_api_preflight()
    assert actual['accepted'] and actual['pyaedt']=='1.0.1'
    assert actual['native_calls']==actual['license_checkouts']==0


def test_generated_preflight_runs_with_no_site_packages_or_repository_pythonpath():
    scratch=Path(__file__).parents[2]/'tmp';scratch.mkdir(exist_ok=True)
    fixtures=Path(__file__).parent/'fixtures'
    sources=[json.loads((fixtures/name).read_text()) for name in ['coax_coupling_mesh0.json','coax_coupling_dual_mesh0.json']]
    sources += [ports.source_input(sources[1],port_accuracy_percent=a) for a in [.5,.25,.05,.025]]
    sources += [ports.source_input(sources[1],port_accuracy_percent=.025,triangle_minimum=n) for n in [1000,4000,16000]]
    sources += [ports.source_input(sources[1],port_accuracy_percent=.025,triangle_minimum=n,curved=True) for n in [1000,4000]]
    sources += [ports.source_input(sources[1],port_accuracy_percent=.025,triangle_minimum=16000,
        curved=True,curved_extension=True)]
    sources += [ports.source_input(sources[1],port_accuracy_percent=.025,triangle_minimum=5000,
        curved=True,curved_5k=True)]
    with tempfile.TemporaryDirectory(prefix='ports-standalone-',dir=scratch) as temporary:
        root=Path(temporary)
        (root/'runner.py').write_text(render_hfss_pyaedt_script(),encoding='utf-8')
        for i,s in enumerate(sources):(root/f'source{i}.json').write_text(json.dumps(s),encoding='utf-8')
        code='''import importlib.util,json,sys
from pathlib import Path
root=Path.cwd()
spec=importlib.util.spec_from_file_location('isolated_generated',root/'runner.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
profiles=sorted(root.glob('source*.json'))
for i in range(len(profiles)):
    evidence=root/('e'+str(i));evidence.mkdir()
    result=module.main(['--input',str(root/('source'+str(i)+'.json')),'--project',str(root/('p'+str(i)+'.aedt')),'--preflight','--version','2024.2','--evidence-dir',str(evidence)])
    report=module.native_data.loads((evidence/'hfss-run-report.yaml').read_bytes())
    checks={c['name']:c for c in report['checks']}
    for name in ['generic_native_solve_profile_admissible','setup_lowering_contracts_valid','outputs_lowering_valid','source_boundary_lowering_valid']:
        assert checks[name]['success'],(i,name,checks[name])
    assert result in (0,2)
assert not any(n=='simulation' or n.startswith('simulation.') for n in sys.modules)
print(json.dumps({'isolated':True,'profiles':len(profiles),'native_launches':0,'site_packages_enabled':not sys.flags.no_site}))
'''
        env=dict(os.environ,PYTHONPATH='')
        result=subprocess.run([sys.executable,'-S','-c',code],cwd=root,env=env,capture_output=True,text=True,timeout=60)
        assert result.returncode==0,result.stdout+'\n'+result.stderr
        assert json.loads(result.stdout.splitlines()[-1])=={'isolated':True,'profiles':13,'native_launches':0,'site_packages_enabled':False}
