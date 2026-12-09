"""Source-only LF contracts. Doubles never constitute native evidence."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
from simulation.adapters.hfss_construction import coax_coupling as coax, coax_lf_expression as lf
from simulation.test_hfss_coax_curvature import source as curved_source


def source():
    value = curved_source()
    value['metadata']['coax_coupling']['lf_expression'] = lf.policy()
    value['metadata']['coax_coupling']['lf_rust_helper_executable'] = 'C:/synthetic/coax-field-loss-reference.exe'
    value['studies'][0]['solver_hints']['coax_lf_expression_policy'] = lf.policy()
    return coax.canonical_input(value)


def native():
    values = dict(lf.VARIABLES)
    magnitude = ['postCoaxP1', 'postCoaxP2']
    design = SimpleNamespace(GetPostProcessingVariables=lambda:list(values),
        GetVariables=lambda:[], GetVariableValue=lambda name:values[name])
    solution = SimpleNamespace(GetAllSources=lambda:['P1','P2'], GetAllSourceModes=lambda:['1','1'],
        GetAllSourceMagnitudes=lambda:list(magnitude), GetAllSourcePhases=lambda:['0deg','0deg'],
        GetIncludePortPostProcessing=lambda:1)
    app = SimpleNamespace(odesign=design, osolution=solution, oproject=SimpleNamespace(
        GetVariables=lambda:[],GetName=lambda:'CanonicalDesign'),desktop_class=SimpleNamespace(aedt_process_id=99),
        modeler=SimpleNamespace(oeditor=SimpleNamespace(GetObjectIDByName=lambda name:{'inner_conductor':46,'outer_conductor':6}[name],
            GetMatchedObjectName=lambda pattern:[],GetObjectsInGroup=lambda group:[])))
    def set_variable(name,value,**options):
        assert options.get('is_post_processing') is True
        values[name]=value;return True
    app.variable_manager=SimpleNamespace(set_variable=set_variable)
    def edit(assigned,**options):
        assert options==dict(include_port_post_processing=True,max_available_power=None,use_incident_voltage=False)
        magnitude[:]=[assigned[p+':1'][0]for p in ['P1','P2']];return True
    app.edit_sources=edit
    return app,values,magnitude


def source_identity(project,run_id='synthetic-owned-source'):
    return dict(run_id=run_id,project_path=str(Path(project).resolve()),owned_pid=99,
        profile=lf.PROFILE,desktop_initial_project_names=[],lineage='new_owned_desktop_create_only_empty_design')


def source_constructor(project,run_id='synthetic-owned-source'):
    identity=source_identity(project,run_id)
    blank=dict(schema='metaclaw.coax-lf-fresh-blank/2',identity=identity,verified=True,output_preexisted=False,
        object_names=[],setup_names=[],excitation_records=[],source_owned_expression_presence={lf.EXPRESSION:False})
    from simulation.adapters.hfss_construction.coax_lf_codec import BLANK_QUERIES
    blank.update(native_object_group_names={name:[]for name in ['Solids','Sheets','Lines','Unclassified']},
        raw_native_roster_getters=[dict(method=name,arguments=args,raw_return_type='list',raw_return_representation='[]')
            for name,args in BLANK_QUERIES],raw_source_owned_presence_getter=dict(method='DoesNamedExpressionExists',
                arguments=[lf.EXPRESSION],raw_return_type='bool',raw_return_representation='False'))
    return dict(schema='metaclaw.coax-lf-recorded-constructor/2',identity=identity,fresh_blank=blank,complete=True,
        native_body_ids={'inner_conductor':46,'outer_conductor':6},raw_native_body_id_getters={
            name:dict(native_type='int',native_representation=str(value))for name,value in [('inner_conductor',46),('outer_conductor',6)]},
        calculator_calls=[dict(method=name,arguments=args,completed=True,raw_return_type='NoneType',raw_return_representation='None')
            for name,args in lf.constructor_commands()],source_owned_expression_after_presence=True,
        raw_source_owned_after_presence_getter=dict(method='DoesNamedExpressionExists',arguments=[lf.EXPRESSION],
            raw_return_type='bool',raw_return_representation='True'))


def test_closed_LF_plan_preserves_legacy_physical_coupon_and_every_gate():
    original=coax.plan(curved_source());new=coax.plan(source())
    assert original['profile']==coax.CURVED_PROFILE and new['profile']==lf.PROFILE and new['accepted']
    for key in ['surviving_nodes','expected_materials','frequencies_hz']:
        assert original[key]==new[key]
    assert source()['studies'][0]['solver_hints']['evidence_policy']==curved_source()['studies'][0]['solver_hints']['evidence_policy']
    for mutate in [lambda v:v['metadata']['coax_coupling']['lf_expression'].update(relative_cache_goal_percent=2),
        lambda v:v['studies'][0]['solver_hints']['coax_lf_expression_policy'].update(cache_intrinsics='changed'),
        lambda v:v['metadata']['coax_coupling'].update(retained_export={'action':'old'}),
        lambda v:v['metadata']['coax_coupling'].update(conductivity_s_m=1e6)]:
        changed=source();mutate(changed);assert not coax.plan(changed)['accepted']


def test_cache_intrinsics_compare_physical_units_not_text():
    result=lf.check_intrinsics("postCoaxP2='500mW' Freq='0.1GHz' postCoaxP1='0.5W' Phase='0rad'")
    assert result['Freq']=='0.1GHz'
    for value in [lf.INTRINSICS.replace('100MHz','100000001Hz'),
        lf.INTRINSICS.replace("postCoaxP1='0.5W'", "postCoaxP1='0.500001W'"),
        lf.INTRINSICS.replace('0.5W','nanW'),lf.INTRINSICS.replace('0.5W','1e-999W'),
        lf.INTRINSICS+" Freq='100MHz'",lf.INTRINSICS+" extra='1'",lf.INTRINSICS.replace(" Phase='0deg'",'')]:
        with pytest.raises(ValueError):lf.check_intrinsics(value)


def test_uncached_design_PP_scope_defaults_and_actual_symbolic_source_binding():
    app,values,magnitudes=native();assert lf.observe_sources(app)['verified']
    values['postCoaxP1']='1000mW';assert lf.observe_sources(app)['verified']
    values['postCoaxP1']='1.000001W'
    with pytest.raises(ValueError):lf.observe_sources(app)
    for bad in ['nanW','1e-999W']:
        values['postCoaxP1']=bad
        with pytest.raises(ValueError):lf.observe_sources(app)
    values.update(lf.VARIABLES);magnitudes[0]='1W'
    with pytest.raises(ValueError):lf.observe_sources(app)
    assert lf.restore_sources(app)['physical_powers_w']==[1.,0.]
    app.oproject.GetVariables=lambda:['postCoaxP1']
    with pytest.raises(ValueError):lf.observe_sources(app)


def definition():
    return json.loads((Path(__file__).parent/'tests/fixtures/coax-lf-v242-native-export-and-setup.json').read_text())['exported_symbolic_clc']


def test_named_definition_is_exact_original_surface_loss_without_bulk_or_half():
    assert lf.validate_named_expression(definition())['average_SI_W']
    with pytest.raises(ValueError):lf.validate_named_expression(definition().replace('Fundamental_Quantity','NameOfExpression'))
    for changed in [definition().replace('SurfaceLossDensity','OhmicLoss'),
        definition().replace('outer_conductor','dielectric'),definition().replace("Operation('+')","Operation('*')"),
        definition().replace("Operation('+')","EnterScalar('0.5')\nOperation('*')"),
        definition().replace(lf.EXPRESSION,'foreign')]:
        with pytest.raises(ValueError):lf.validate_named_expression(changed)


def test_cache_retains_both_pass_and_frequency_with_no_missing_extra_or_duplicate_mode():
    assert lf.validate_cache_modes("['Pass','Freq']")==['Pass','Freq']
    assert lf.validate_cache_modes("('Freq','Pass')")==['Freq','Pass']
    for raw in ["[]","['Pass']","['Freq']","['Pass','Freq','Other']","['Pass','Pass']","True","None"]:
        with pytest.raises(ValueError):lf.validate_cache_modes(raw)


def test_instance_local_original_analyze_once_then_observation_before_backend_save():
    events=[]
    class App:
        def analyze_setup(self,*args,**kwargs):events.append(('Analyze',args,kwargs));return True
    app=App();other=App();original=app.analyze_setup
    def observe():events.append('cache+resident+restore');return True
    with lf.after_analyze_observer(app,observer=observe):
        assert app.analyze_setup('coax_full_network',cores=4,tasks=1) is True
        events.append('backendSave')
        assert other.analyze_setup.__func__ is original.__func__
    assert events==[('Analyze',('coax_full_network',),{'cores':4,'tasks':1}),'cache+resident+restore','backendSave']
    assert app.analyze_setup==original and 'analyze_setup'not in app.__dict__


def test_a_hidden_second_attempt_cannot_admit_or_inflate_actual_original_call_count():
    events=[];app=SimpleNamespace(analyze_setup=lambda:events.append('original')or True)
    with pytest.raises(ValueError,match='genuine original Analyze'):
        with lf.after_analyze_observer(app,observer=lambda:True) as receipt:
            assert app.analyze_setup()is True
            with pytest.raises(ValueError,match='original native Analyze'):
                app.analyze_setup()
            assert receipt['original_native_call_count']==1
    assert events==['original']


def test_zero_call_normal_context_refuses_but_an_original_pre_call_exception_is_preserved():
    app=SimpleNamespace(analyze_setup=lambda:True);original=app.analyze_setup
    with pytest.raises(ValueError,match='genuine original Analyze'):
        with lf.after_analyze_observer(app,observer=lambda:True) as receipt:
            assert receipt['original_native_call_count']==0
    assert app.analyze_setup is original
    with pytest.raises(RuntimeError,match='original before call'):
        with lf.after_analyze_observer(app,observer=lambda:True):
            raise RuntimeError('original before call')
    assert app.analyze_setup is original


@pytest.mark.parametrize('mode',['native_false','native_exception','observation_false','observation_exception'])
def test_no_failed_analyze_or_observation_can_be_converted_to_success_and_method_always_restored(mode):
    events=[]
    def original(*args,**kwargs):
        events.append('Analyze')
        if mode=='native_exception':raise RuntimeError('native refusal')
        return mode!='native_false'
    def observe():
        events.append('observe')
        if mode=='observation_exception':raise RuntimeError('observation refusal')
        return mode!='observation_false'
    app=SimpleNamespace(analyze_setup=original)
    try:
        with lf.after_analyze_observer(app,observer=observe):
            result=app.analyze_setup('coax_full_network')
            assert mode=='native_false' and result is False
    except (ValueError,RuntimeError):
        assert mode!='native_false'
    assert app.analyze_setup is original
    assert events==(['Analyze']if mode.startswith('native_')else['Analyze','observe'])
