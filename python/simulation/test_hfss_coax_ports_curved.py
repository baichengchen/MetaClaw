"""Source-only curved PortsOnly contracts; fixtures supply no native evidence."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile

import pytest

from simulation.adapters.hfss_construction import coax_coupling as coax
from simulation.adapters.hfss_construction import coax_curvature as curvature
from simulation.adapters.hfss_construction import coax_ports_only as ports
from simulation.adapters.hfss_construction import coax_ports_resources as resources
from simulation.adapters.hfss_construction.backend import load_backend
from simulation.adapters.hfss_construction.canonical_design import validate_design, discrete_source_contract
from simulation.adapters.hfss_construction.setups import construction_policy_spec, verify_saved_setups
from simulation.simir import validate_simir
from simulation.test_hfss_coax_curvature import native_text
from simulation.test_hfss_coax_ports_only import profile


def source(minimum=1000,*,extension=False,fivek=False):
    template=json.loads((Path(__file__).parent/'fixtures/coax_coupling_dual_mesh0.json').read_text())
    return ports.source_input(template,port_accuracy_percent=.025,triangle_minimum=minimum,curved=True,
        curved_extension=extension,curved_5k=fivek)


@pytest.fixture
def scratch():
    root=Path(__file__).parents[2]/'tmp';root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='coax-curved-ports-',dir=root) as directory:
        yield Path(directory)


@pytest.mark.parametrize('minimum',[1000,4000])
def test_distinct_curved_ports_source_binds_common_controls_and_preserves_physics(minimum,scratch):
    s=source(minimum);coupon=s['metadata']['coax_coupling'];study=s['studies'][0]
    template=json.loads((Path(__file__).parent/'fixtures/coax_coupling_dual_mesh0.json').read_text())
    legacy=ports.source_input(template,port_accuracy_percent=.025,triangle_minimum=minimum)
    assert not validate_simir(s)
    assert validate_design(s,rebuild=True)['kind']=='uniform_coax'
    assert coax.plan(s)['accepted'] and coax.plan(s)['profile']==ports.CURVED_PROFILE
    assert not coax.plan(s)['physical_qualified'] and not coax.plan(s)['full_3d_solve']
    assert ports.curved_surface_controls()==coax.curved_surface_hints(0)==curvature.policy(s)
    assert coupon['mesh_index']==0 and coupon['numerical_surface']==coupon['numerical_policy']['curved_surface']
    assert study['solver_hints']['coax_ports_only_policy']==coupon['numerical_policy']
    for key in ['nodes','materials','excitations','boundaries','frames']:
        assert s[key]==legacy[key]
    assert study['mesh']==legacy['studies'][0]['mesh']=={'resolution':'adaptive','local_refinements':[]}
    assert study['sweeps']==[] and study['outputs']==[ports.output_spec()]
    p=construction_policy_spec(study,load_backend())
    expected={'SolveType':'PortsOnly','IsEnabled':True,'PortAccuracy':.025,
        'SetPortMinMaxTri':True,'PortMinTri':minimum,'PortMaxTri':4*minimum,'BasisOrder':1}
    assert p['props']==expected
    contract=resources.from_study(study,excitation_count=6)
    assert contract['curved_surface']==curvature.policy(s)
    assert ports.admitted_resource_setup(contract,expected)
    registry=[x for port in ['P1','P2'] for mode in [1,2,3] for x in [f'{port}:{mode}','Wave Port']]
    source_hfss=SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda name:
        SimpleNamespace(GetExcitations=lambda:registry)))
    binding=ports.source_registry(source_hfss,[{'readback_verified':True}]*2)
    assert discrete_source_contract(study,binding,s)==contract
    # Exercise the real solve dispatcher, stopping before any Desktop lookup.
    with pytest.raises(RuntimeError,match='Desktop registry readback surface'):
        load_backend().solve_setup_with_resource_contract(SimpleNamespace(),SimpleNamespace(),
            resource_contract={'accepted':True,'request':{'tasks':1,'cores':4,'gpus':0,
                'analyze_gpus_argument':None,'use_auto_settings':False,'blocking':True}},
            host_dso_transaction={'accepted':True,'launch_permitted_by_prelaunch_authority':True,
                'host_terminal_required_after_release':True},evidence_policy=p,evidence_dir=scratch,
            run_id='curved-ports-no-native',bound_input_manifest_sha256='',runner_sha256='',
            discrete_profile_contract=contract)
    raw=profile().replace(b'  Solution Process   Elapsed',
        f'  Matrix Assembly  00:00:01 00:00:01 10 M Tetrahedra: 2014, P1 Triangles: {minimum}, P2 Triangles: {minimum+1}\n'.encode()+b'  Solution Process   Elapsed')
    assessed=resources.assess(raw,expected_project='CanonicalDesign',expected_design='HFSSDesign1',
        expected_setup='coax_ports_only',expected_frequency='14.01GHz',contract=contract)
    assert assessed['accepted'] and not assessed['scientific_validation_verified']
    assert not assessed['native_2d_convergence_verified']
    # No separate setter: exercise the unchanged common implementation.
    calls=[]
    mesh=SimpleNamespace(assign_initial_mesh=lambda **kwargs:calls.append(kwargs) or True)
    setter=curvature.apply(SimpleNamespace(mesh=mesh),s)
    assert setter['setter_returned_true'] and calls==[curvature.arguments(s)]
    assert calls[0]['surface_deviation']=='0.39000000000000001um'
    assert calls[0]['normal_deviation']=='3deg' and calls[0]['curvilinear'] is True


@pytest.mark.parametrize('key,value',[
    ('curvilinear',False),('curvilinear',1),('dynamic_surface_resolution',True),
    ('dynamic_surface_resolution',0),('surface_deviation',{'value':.3901,'unit':'um'}),
    ('surface_deviation',{'value':float('nan'),'unit':'um'}),
    ('surface_deviation',{'value':0.,'unit':'um'}),
    ('normal_deviation',{'value':3.01,'unit':'deg'}),
    ('normal_deviation',{'value':3.,'unit':'rad'}),('aspect_ratio',12.),
    ('method','TAU'),('flex_mesh',True),('fallback',False),('phi',False),
    ('auto_model_resolution',False),('auto_model_resolution',1),('extra',True),
])
def test_changed_or_coerced_surface_controls_refuse_source_and_runtime(key,value):
    s=source();policy=s['metadata']['coax_coupling']['numerical_policy']
    policy['curved_surface'][key]=value
    s['metadata']['coax_coupling']['numerical_surface']=deepcopy(policy['curved_surface'])
    s['studies'][0]['solver_hints']['coax_ports_only_policy']=deepcopy(policy)
    assert not coax.plan(s)['accepted']
    with pytest.raises(ValueError):resources.from_study(s['studies'][0],excitation_count=6)
    good=source();contract=resources.from_study(good['studies'][0],excitation_count=6)
    contract['curved_surface'][key]=value
    assert not ports.admitted_resource_setup(contract,ports.setup_policy(good['studies'][0])['props'])


@pytest.mark.parametrize('mutation',[
    lambda s:s['metadata']['coax_coupling'].pop('numerical_surface'),
    lambda s:s['metadata']['coax_coupling']['numerical_policy'].pop('curved_surface'),
    lambda s:s['studies'][0]['solver_hints']['coax_ports_only_policy'].pop('curved_surface'),
    lambda s:s['metadata']['coax_coupling'].update(mesh_index=1),
    lambda s:s['metadata']['coax_coupling'].update(mesh_index=False),
    lambda s:s['metadata']['coax_coupling']['numerical_surface'].update(curvilinear=1),
    lambda s:s['metadata']['coax_coupling']['numerical_surface'].update(dynamic_surface_resolution=0),
    lambda s:s['metadata']['coax_coupling'].update(numerical_accuracy=coax.second_order_hints()),
    lambda s:s['metadata']['coax_coupling'].update(retained_resume={}),
    lambda s:s['metadata']['coax_coupling'].update(retained_export={}),
    lambda s:s['studies'][0]['sweeps'].append({'name':'forbidden'}),
    lambda s:s['studies'][0]['mesh']['local_refinements'].append({'id':'forbidden'}),
    lambda s:s['studies'][0]['solver_hints']['evidence_policy'].update(basis_order=2),
])
def test_missing_binding_or_mixed_family_is_not_admitted(mutation):
    s=source();mutation(s)
    assert not coax.plan(s)['accepted']


def test_curved_family_rejects_unfrozen_roster_and_legacy_output_remains_exact():
    template=json.loads((Path(__file__).parent/'fixtures/coax_coupling_dual_mesh0.json').read_text())
    for accuracy,minimum,curved in [(.05,1000,True),(.025,None,True),(.025,16000,True),(.025,1000,1)]:
        with pytest.raises(ValueError):ports.source_input(template,port_accuracy_percent=accuracy,
            triangle_minimum=minimum,curved=curved)
    for accuracy in ports.PORT_ACCURACY_PROFILES_PERCENT:
        s=ports.source_input(template,port_accuracy_percent=accuracy)
        policy=s['metadata']['coax_coupling']['numerical_policy']
        assert 'curved_surface' not in policy and 'numerical_surface' not in s['metadata']['coax_coupling']
        assert coax.plan(s)['profile']==ports.PROFILE
        assert ports.setup_policy(s['studies'][0])['props']==dict(SolveType='PortsOnly',IsEnabled=True,PortAccuracy=accuracy)
        assert resources.from_study(s['studies'][0],excitation_count=6)=={
            'schema':ports.RESOURCE_SCHEMA,'policy':ports.POLICY,'frequency_hz':14.01e9,
            'mode_roster':ports.EXPRESSIONS,'tasks':1,'allocated_cores':4,'gpus':0,
            'native_2d_convergence_required_separately':True,'port_accuracy_percent':accuracy}
    for minimum in ports.TRIANGLE_MINIMUMS:
        s=ports.source_input(template,port_accuracy_percent=.025,triangle_minimum=minimum)
        assert coax.plan(s)['profile']==ports.TRIANGLE_PROFILE
        assert 'curved_surface' not in resources.from_study(s['studies'][0],excitation_count=6)


def test_curved_ports_reuse_serialized_saved_and_reopened_native_parser(scratch):
    s=source();raw=native_text();path=scratch/'structural-fixture.aedt'
    path.write_text(raw)
    for phase in ['saved_before_reopen','fresh_reopen_before_analyze']:
        readback=curvature.verify_saved(s,path,phase=phase)
        assert readback['verified'] and not readback['cached_PyAEDT_properties_used']
        assert not readback['scientific_validation_verified']
    for before,after in [("'0.00039mm'","'3.9e-7meter'"),
        ("NormalDev='3deg'","NormalDev='0.05235987755982989rad'"),('AspectRatio=10','AspectRatio=1e1')]:
        path.write_text(raw.replace(before,after))
        assert curvature.verify_saved(s,path,phase='saved_before_reopen')['verified']
    for before,after in [("'0.00039mm'","'0.0003901mm'"),("'0.00039mm'","'nanmm'"),
        ("'0.00039mm'","'1e-999mm'"),("NormalDev='3deg'","NormalDev='3.01deg'"),
        ("NormalDev='3deg'","NormalDev='nandeg'"),("NormalDev='3deg'","NormalDev='1e-999deg'"),
        ("NormalDev='3deg'",'NormalDev=3'),('Apply=true','Apply=false'),
        ('DynamicSurfaceResolution=false','DynamicSurfaceResolution=true')]:
        path.write_text(raw.replace(before,after))
        with pytest.raises((ValueError,RuntimeError)):
            curvature.verify_saved(s,path,phase='fresh_reopen_before_analyze')


@pytest.mark.parametrize('minimum,extension,fivek',[(1000,False,False),(4000,False,False),(16000,True,False),(5000,False,True)])
def test_curved_basis1_is_explicitly_saved_and_reopened_not_a_default_inference(minimum,extension,fivek,scratch):
    study=source(minimum,extension=extension,fivek=fivek)['studies'][0]
    expected=ports.setup_policy(study)['props']
    assert expected['BasisOrder']==1
    raw="""$begin 'AnsoftProject'
$begin 'HFSSModel'
$begin 'AnalysisSetup'
$begin 'SolveSetups'
$begin 'coax_ports_only'
Frequency='14010MHz'
SolveType='PortsOnly'
IsEnabled=true
PortAccuracy=.025
SetPortMinMaxTri=true
"""+f'PortMinTri={minimum}\nPortMaxTri={16000 if fivek else 4*minimum}\n'+"""BasisOrder=1
$end 'coax_ports_only'
$end 'SolveSetups'
$end 'AnalysisSetup'
$end 'HFSSModel'
$end 'AnsoftProject'
"""
    path=scratch/'saved-setup-fixture.aedt';path.write_text(raw)
    record={'setup':'coax_ports_only','frequency_expression':'14.01GHz',
        'setup_policy':{'expected_props':expected},'frequency_sweeps':[]}
    for phase in ['saved_before_reopen','fresh_reopen_before_analyze']:
        assert verify_saved_setups(path,[record])['verified'],phase
    for value in ['2','true','nan','1e-9999']:
        path.write_text(raw.replace('BasisOrder=1','BasisOrder='+value))
        with pytest.raises(RuntimeError,match='property mismatch'):verify_saved_setups(path,[record])
    path.write_text(raw.replace('BasisOrder=1\n',''))
    with pytest.raises(RuntimeError,match='property mismatch'):verify_saved_setups(path,[record])


@pytest.mark.parametrize('minimum,extension,fivek',[(1000,False,False),(4000,False,False),(16000,True,False),(5000,False,True)])
def test_existing_canonical_dispatch_selects_six_modes_2d_resources_and_gamma_only(minimum,extension,fivek,scratch,monkeypatch):
    """Run the actual dispatcher with ALL external/native boundaries replaced.

    Preparation, Desktop, ownership, construction and Analyze are test doubles.
    The test stops at the Gamma reader boundary; it cannot assert completion.
    """
    import ansys.aedt.core as aedt
    from simulation.adapters.hfss_construction import canonical_design as canonical
    from simulation.adapters.hfss_construction import mesh_operations, material_assignment
    s=source(minimum,extension=extension,fivek=fivek);calls=[];project=scratch/'structural.aedt';project.write_text(native_text())
    raw=[x for port in ['P1','P2'] for mode in [1,2,3] for x in [f'{port}:{mode}','Wave Port']]
    boundary=SimpleNamespace(GetBoundaries=lambda:[],GetExcitations=lambda:raw)
    project_object=SimpleNamespace(GetName=lambda:'structural')
    native=SimpleNamespace(GetProjectList=lambda:[],CloseProject=lambda name:None,
        OpenProject=lambda path:project_object)
    desktop=SimpleNamespace(odesktop=native,aedt_process_id=123)
    setup=SimpleNamespace(name='coax_ports_only')
    hfss=SimpleNamespace(desktop_class=SimpleNamespace(aedt_process_id=123,port=0),
        modeler=SimpleNamespace(object_names=[]),oproject=project_object,
        odesign=SimpleNamespace(GetModule=lambda name:boundary),get_setup=lambda name:setup,
        save_project=lambda:True)
    monkeypatch.setattr(aedt,'Desktop',lambda **kwargs:desktop)
    monkeypatch.setattr(aedt,'Hfss',lambda **kwargs:hfss)
    # No canonical preparation or process/native API is executed by this test.
    monkeypatch.setattr(canonical,'prepare',lambda *a:(s,{'purpose':'structural-no-native'},{}))
    monkeypatch.setattr(canonical,'admission',lambda *a:({},{}))
    monkeypatch.setattr(canonical,'terminal_bound',lambda *a:None)
    monkeypatch.setattr(canonical,'file_record',lambda path:{'path':str(path)})
    built=dict(accepted=True,output_sha256='structural-placeholder-no-digest-computed',
        node_object_map={},measured_geometry={'boolean_consumed_node_ids':[n['id'] for n in s['nodes']]},
        setups=[],port_excitations=[{'readback_verified':True}]*2)
    monkeypatch.setattr(canonical,'build_one',lambda *a,**kw:built)
    monkeypatch.setattr(canonical,'reopen_mesh_record',lambda *a:{})
    monkeypatch.setattr(mesh_operations,'verify_reopened_mesh',lambda *a:{})
    monkeypatch.setattr(material_assignment,'verify_reopened_assignments',lambda *a:{})
    for name in ['require_pinned_runtime','require_installed_aedt','require_launch_environment',
        'apply_settings','restore_settings','bind_project_lock']:
        monkeypatch.setattr(canonical.owned_transport,name,lambda *a,**kw:None)
    monkeypatch.setattr(canonical.owned_transport,'reserve_loopback_port',lambda:0)
    monkeypatch.setattr(canonical.owned_transport,'desktop_launch_options',lambda port:{})
    monkeypatch.setattr(canonical.owned_transport,'capture_owned_session',lambda *a,**kw:
        {'process':{'process_id':123},'cleanup_authorized':False})
    for name in ['aperture_geometry','material_and_geometry','verify_reopened_sweeps']:
        monkeypatch.setattr(coax,name,lambda *a,**kw:{'accepted':True})
    def forbidden(*a,**kw):
        raise AssertionError('PortsOnly must not enter one-mode source or3D field/export gates')
    for name in ['source_state','export_observations','field_solution','network_export_roles']:
        monkeypatch.setattr(coax,name,forbidden)
    source_registry=ports.source_registry
    def registry(*a,**kw):
        result=source_registry(*a,**kw);calls.append('six-mode-source-registry');return result
    monkeypatch.setattr(ports,'source_registry',registry)
    def solve(*a,**kw):
        assert kw['discrete_profile_contract']==resources.from_study(s['studies'][0],excitation_count=6)
        assert kw['evidence_policy']['props']['SolveType']=='PortsOnly'
        calls.append('2d-resource-solve-boundary')
        return {'accepted':True,'analyze_setup_returned_true':True}
    convergence=resources.convergence
    def two_d_convergence(*a):
        result=convergence(*a);assert not result['native_2d_convergence_verified']
        calls.append('2d-convergence-unknown');return result
    monkeypatch.setattr(resources,'convergence',two_d_convergence)
    def gamma(*a,**kw):
        assert a[1] is s and a[2]=='coax_ports_only'
        assert kw['binding']['port_names']==['P1','P2']
        calls.append('Gamma-readback-boundary')
        raise RuntimeError('structural-test-stopped-before-Gamma-native-call')
    monkeypatch.setattr(ports,'export_gamma',gamma)
    backend=SimpleNamespace(inventory_aedt_family_processes=lambda:[],
        safe_name=lambda value:value,
        sha256_file=lambda *a:'structural-placeholder-no-digest-computed',native_quantities=SimpleNamespace(),
        json_safe=lambda value:value,write_json_create_once=lambda *a:None,
        create_pre_solve_project_checkpoint=lambda *a,**kw:{},
        solver_error_message_snapshot=lambda *a:[],solver_message_delta=lambda *a:[],
        solve_setup_with_resource_contract=solve,export_sparameter_touchstone_outputs=forbidden)
    args=SimpleNamespace(run_id='structural-no-native',solve=True,preflight=False,checkpoint_dir=scratch)
    bound={'manifest_sha256':'','manifest':{'files':{'hfss/runner.py':''}}}
    code,report=canonical.dispatch(args,bound_runtime=bound,input_path=scratch/'not-prepared.json',
        project_path=project,export_dir=scratch,evidence_dir=scratch,backend=backend)
    assert calls==['six-mode-source-registry','six-mode-source-registry',
        '2d-resource-solve-boundary','2d-convergence-unknown','Gamma-readback-boundary'],report.get('error')
    assert code==2 and report['error']['message']=='structural-test-stopped-before-Gamma-native-call'
    assert not report['solver_execution_verified'] and not report['scientific_validation_verified']
    assert not report['convergence_verified'] and 'coax_observations' not in report


def test_min16000_extension_is_versioned_opt_in_and_preserves_old_curved_roster(scratch):
    s=source(16000,extension=True);study=s['studies'][0];policy=s['metadata']['coax_coupling']['numerical_policy']
    assert policy['curved_extension']==ports.CURVED_EXTENSION
    assert coax.plan(s)['accepted'] and coax.plan(s)['profile']==ports.CURVED_EXTENSION_PROFILE
    assert not coax.plan(s)['physical_qualified'] and not validate_simir(s)
    assert validate_design(s,rebuild=True)['kind']=='uniform_coax'
    previous=source(4000)
    for key in ['nodes','materials','excitations','boundaries','frames']:
        assert s[key]==previous[key]
    assert s['metadata']['coax_coupling']['numerical_surface']==curvature.policy(s)==ports.curved_surface_controls()
    assert study['mesh']=={'resolution':'adaptive','local_refinements':[]} and study['sweeps']==[]
    props=ports.setup_policy(study)['props']
    assert props==dict(SolveType='PortsOnly',IsEnabled=True,PortAccuracy=.025,BasisOrder=1,
        SetPortMinMaxTri=True,PortMinTri=16000,PortMaxTri=64000)
    contract=resources.from_study(study,excitation_count=6)
    assert contract['curved_extension']==ports.CURVED_EXTENSION and ports.admitted_resource_setup(contract,props)
    raw=profile().replace(b'  Solution Process   Elapsed',
        b'  Matrix Assembly  00:00:01 00:00:01 10 M Tetrahedra: 2014, P1 Triangles: 16000, P2 Triangles: 16001\n  Solution Process   Elapsed')
    args=dict(expected_project='CanonicalDesign',expected_design='HFSSDesign1',expected_setup='coax_ports_only',expected_frequency='14.01GHz',contract=contract)
    assert resources.assess(raw,**args)['accepted']
    assert not resources.assess(raw.replace(b'P2 Triangles: 16001',b'P2 Triangles: 15999'),**args)['accepted']
    path=scratch/'extension-structural.aedt';path.write_text(native_text())
    for phase in ['saved_before_reopen','fresh_reopen_before_analyze']:
        assert curvature.verify_saved(s,path,phase=phase)['verified']
    for before,after in [("'0.00039mm'","'3.9e-7meter'"),("NormalDev='3deg'","NormalDev='0.05235987755982989rad'")]:
        path.write_text(native_text().replace(before,after))
        assert curvature.verify_saved(s,path,phase='fresh_reopen_before_analyze')['verified']
    for before,after in [("'0.00039mm'","'0.0003901mm'"),("'0.00039mm'","'nanmm'"),("'0.00039mm'","'1e-999mm'")]:
        path.write_text(native_text().replace(before,after))
        with pytest.raises((ValueError,RuntimeError)):curvature.verify_saved(s,path,phase='fresh_reopen_before_analyze')
    with pytest.raises(ValueError):source(16000)
    for minimum in [1000,4000]:
        old=source(minimum)
        assert coax.plan(old)['profile']==ports.CURVED_PROFILE
        assert 'curved_extension' not in old['metadata']['coax_coupling']['numerical_policy']
        assert 'curved_extension' not in resources.from_study(old['studies'][0],excitation_count=6)


@pytest.mark.parametrize('marker',[None,False,True,1,'unknown','curved_ports_min16000_extension_v2',{}])
def test_min16000_missing_unknown_or_coerced_marker_refuses_all_admission_layers(marker):
    s=source(16000,extension=True)
    policy=s['metadata']['coax_coupling']['numerical_policy']
    if marker is None:policy.pop('curved_extension')
    else:policy['curved_extension']=marker
    s['studies'][0]['solver_hints']['coax_ports_only_policy']=deepcopy(policy)
    assert not coax.plan(s)['accepted']
    with pytest.raises(ValueError):resources.from_study(s['studies'][0],excitation_count=6)
    good=source(16000,extension=True);contract=resources.from_study(good['studies'][0],excitation_count=6)
    if marker is None:contract.pop('curved_extension')
    else:contract['curved_extension']=marker
    assert not ports.admitted_resource_setup(contract,ports.setup_policy(good['studies'][0])['props'])


@pytest.mark.parametrize('minimum,curved,extension',[(1000,True,True),(4000,True,True),(32000,True,True),
    (16000,False,True),(16000,True,1),(16000,True,ports.CURVED_EXTENSION),(16000.,True,True)])
def test_extension_does_not_broaden_other_counts_or_coerce_source_opt_in(minimum,curved,extension):
    template=json.loads((Path(__file__).parent/'fixtures/coax_coupling_dual_mesh0.json').read_text())
    with pytest.raises(ValueError):ports.source_input(template,port_accuracy_percent=.025,
        triangle_minimum=minimum,curved=curved,curved_extension=extension)


def test_separate5k_optin_changes_only_native_minimum_and_keeps_observed_maximum(scratch):
    s=source(5000,fivek=True);previous=source(4000)
    assert coax.plan(s)['accepted'] and coax.plan(s)['profile']==ports.CURVED_5K_PROFILE
    assert not coax.plan(s)['physical_qualified'] and not validate_simir(s)
    assert validate_design(s,rebuild=True)['kind']=='uniform_coax'
    for key in ['nodes','materials','excitations','boundaries','frames']:
        assert s[key]==previous[key]
    assert s['metadata']['coax_coupling']['numerical_surface']==previous['metadata']['coax_coupling']['numerical_surface']
    assert curvature.policy(s)==ports.curved_surface_controls()
    study=s['studies'][0];policy=study['solver_hints']['coax_ports_only_policy']
    assert policy['curved_extension']==ports.CURVED_5K_EXTENSION
    assert policy['triangle_refinement']=={'kind':'native_port_min5000_max16000_v1','minimum':5000,'maximum':16000}
    props=ports.setup_policy(study)['props'];old=ports.setup_policy(previous['studies'][0])['props']
    assert {k:(old[k],props[k]) for k in old if old[k]!=props[k]}=={'PortMinTri':(4000,5000)}
    assert props['PortMaxTri']==16000 and props['BasisOrder']==1
    contract=resources.from_study(study,excitation_count=6)
    assert contract['curved_extension']==ports.CURVED_5K_EXTENSION and ports.admitted_resource_setup(contract,props)
    raw=profile().replace(b'  Solution Process   Elapsed',
        b'  Matrix Assembly  00:00:01 00:00:01 10 M Tetrahedra: 2014, P1 Triangles: 5000, P2 Triangles: 5001\n  Solution Process   Elapsed')
    args=dict(expected_project='CanonicalDesign',expected_design='HFSSDesign1',expected_setup='coax_ports_only',expected_frequency='14.01GHz',contract=contract)
    assert resources.assess(raw,**args)['accepted']
    assert not resources.assess(raw.replace(b'P1 Triangles: 5000',b'P1 Triangles: 4999'),**args)['accepted']
    path=scratch/'5k-curvature-structural.aedt'
    for text in [native_text(),native_text().replace("'0.00039mm'","'3.9e-7meter'")]:
        path.write_text(text)
        assert curvature.verify_saved(s,path,phase='fresh_reopen_before_analyze')['verified']
    for value in ['0.0003901mm','nanmm','1e-999mm']:
        path.write_text(native_text().replace('0.00039mm',value))
        with pytest.raises((ValueError,RuntimeError)):curvature.verify_saved(s,path,phase='fresh_reopen_before_analyze')
    assert study['sweeps']==[] and study['mesh']=={'resolution':'adaptive','local_refinements':[]}
    with pytest.raises(ValueError):source(5000)
    with pytest.raises(ValueError):ports.triangle_controls(5000)
    assert coax.plan(source(16000,extension=True))['profile']==ports.CURVED_EXTENSION_PROFILE


@pytest.mark.parametrize('field,value',[('curved_extension',None),('curved_extension',True),
    ('curved_extension','unknown'),('curved_extension',ports.CURVED_EXTENSION),
    ('triangle_refinement',{'kind':'native_port_minmax_triangle_roster_v1','minimum':5000,'maximum':16000}),
    ('triangle_refinement',{'kind':'native_port_min5000_max16000_v1','minimum':5000,'maximum':20000}),
    ('triangle_refinement',{'kind':'native_port_min5000_max16000_v1','minimum':5000.,'maximum':16000}),
    ('triangle_refinement',{'kind':'native_port_min5000_max16000_v1','minimum':5000,'maximum':True})])
def test_5k_unknown_mixed_or_coerced_policy_refuses_source_and_resource_layers(field,value):
    s=source(5000,fivek=True);policy=s['metadata']['coax_coupling']['numerical_policy']
    if value is None:policy.pop(field)
    else:policy[field]=value
    s['studies'][0]['solver_hints']['coax_ports_only_policy']=deepcopy(policy)
    assert not coax.plan(s)['accepted']
    with pytest.raises(ValueError):resources.from_study(s['studies'][0],excitation_count=6)
    good=source(5000,fivek=True);contract=resources.from_study(good['studies'][0],excitation_count=6)
    if value is None:contract.pop(field)
    else:contract[field]=value
    assert not ports.admitted_resource_setup(contract,ports.setup_policy(good['studies'][0])['props'])


@pytest.mark.parametrize('minimum,curved,extension,fivek',[(4000,True,False,True),(5000,False,False,True),
    (5000,True,True,True),(5000.,True,False,True),(5000,True,False,1),(5000,True,False,'yes')])
def test_5k_api_requires_its_own_exact_integer_boolean_optin(minimum,curved,extension,fivek):
    template=json.loads((Path(__file__).parent/'fixtures/coax_coupling_dual_mesh0.json').read_text())
    with pytest.raises(ValueError):ports.source_input(template,port_accuracy_percent=.025,
        triangle_minimum=minimum,curved=curved,curved_extension=extension,curved_5k=fivek)
