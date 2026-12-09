"""Distinct common-copper-loss convergence profile; no solver or RF equations.

Native returns are observations, never sufficient admission. This module owns
the explicit PP source contexts, named native loss definition and saved/reopen
checks. Existing coax profiles and their C26 field identities stay unchanged.
"""
from copy import deepcopy
from pathlib import Path
from contextlib import contextmanager
import ast
import json
import math
import re
import time

KIND = 'common_copper_loss_multifrequency_v1'
PROFILE = 'finite_copper_coax_lf_loss_convergence_v1'
ACTION = 'fresh_multifrequency_common_copper_loss_convergence'
EXPRESSION = 'CoaxCommonCopperLoss'
VARIABLES = {'postCoaxP1': '1W', 'postCoaxP2': '0W'}
COMMON = {'postCoaxP1': '0.5W', 'postCoaxP2': '0.5W'}
INTRINSICS = "Freq='100MHz' Phase='0deg' postCoaxP1='0.5W' postCoaxP2='0.5W'"


def require(ok, message):
    if not ok:
        raise ValueError('Coax LF loss convergence: '+message)


def policy():
    return {'kind': KIND, 'action': ACTION, 'adaptive_frequencies': ['100MHz', '14.01GHz'],
        'relative_cache_goal_percent': 1, 'expression': EXPRESSION,
        'quantity': 'SurfaceLossDensity', 'assignments': ['inner_conductor', 'outer_conductor'],
        'variable_scope': 'design', 'PP_defaults': dict(VARIABLES), 'common_context': dict(COMMON),
        'cache_intrinsics': INTRINSICS, 'phase': '0deg', 'include_port_post_processing': True}


def selected(simir):
    return simir.get('metadata', {}).get('coax_coupling', {}).get('lf_expression', {}).get('kind') == KIND


def plan(simir, *, base_plan):
    result = {'profile': PROFILE, 'accepted': False, 'reasons': []}
    try:
        c = simir['metadata']['coax_coupling']
        require(c['lf_expression'] == policy() and c['mesh_index'] == 0,
            'Exact distinct first-curved LF source policy required')
        study = simir['studies'][0]
        require(study['solver_hints'].get('coax_lf_expression_policy') == policy(),
            'Coupon and study LF contexts must be identical')
        helper = c.get('lf_rust_helper_executable')
        require(isinstance(helper, str) and 0 < len(helper) <= 4096 and '\0' not in helper
            and Path(helper).name == 'coax-field-loss-reference.exe', 'Explicit bounded Rust helper required')
        require(not any(k in c for k in ['retained_resume', 'retained_export']),
            'New LF solves cannot inherit a retained solution')
        original = deepcopy(simir)
        original['metadata']['coax_coupling'].pop('lf_expression')
        original['metadata']['coax_coupling'].pop('lf_rust_helper_executable')
        original['studies'][0]['solver_hints'].pop('coax_lf_expression_policy')
        result = base_plan(original)
        require(result['accepted'] and result['profile'] == 'finite_copper_coax_curved_second_order_v1',
            'Unchanged C26 geometry/material/ports/curvature/S gates required')
        result = dict(result, profile=PROFILE, coupon=c, lf_expression=policy(),
            fresh_analysis_required=True, native_execution_verified=False)
    except (KeyError, TypeError, ValueError) as error:
        result = dict(profile=PROFILE, accepted=False, reasons=[str(error)])
    return result


def source(simir):
    from . import coax_coupling
    require(selected(simir) and coax_coupling.plan(simir)['accepted'], 'Exact typed LF source required')
    return policy()


def support(simir):
    if not selected(simir):
        return {}
    source(simir)
    from .coax_terminal_recovery import helper_capabilities
    path = Path(simir['metadata']['coax_coupling']['lf_rust_helper_executable']).resolve(strict=True)
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 16*1024*1024,
        'Bounded compiled single-Rust-solver helper required')
    helper_capabilities(path)
    return {'hfss/coax-lf/rust/coax-field-loss-reference.exe': path}


def _quantities():
    from . import quantities
    return quantities


def _codec():
    from . import coax_lf_codec
    return coax_lf_codec


def check_intrinsics(raw, quantities=None):
    q = quantities or _quantities()
    raw = _codec().decode_quotes_once(raw)
    require(isinstance(raw, str) and len(raw) <= 1024, 'Bounded native cache intrinsic record required')
    pairs = re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*'([^']*)'", raw)
    remaining = re.sub(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*'([^']*)'", '', raw)
    require(not remaining.strip() and len(pairs) == 4 and len(dict(pairs)) == 4,
        'One exact frequency/phase/two-PP-variable cache context required')
    actual = dict(pairs)
    expected = {'Freq': ('100MHz', 'frequency'), 'Phase': ('0deg', 'angle'),
        **{k: (v, 'power') for k, v in COMMON.items()}}
    require(set(actual) == set(expected) and all((
        _codec().rf_equal(v,actual[k],dimension=dimension,quantities=q) if dimension in {'power','angle'}
        else q.quantities_equal(v,actual[k],dimension=dimension,allow_unit_conversion=True))
        for k, (v, dimension) in expected.items()),
        'Actual native cache frequency/source/phase differs')
    return actual


def observe_sources(hfss, *, common=False):
    """Uncached design-owned PP variables AND symbolic source bindings."""
    q = _quantities()
    d = hfss.odesign; module = hfss.osolution
    expected = COMMON if common else VARIABLES
    actual_pp = list(d.GetPostProcessingVariables())
    project_names = list(hfss.oproject.GetVariables())
    require(set(actual_pp) == set(VARIABLES) and len(actual_pp) == 2
        and not set(VARIABLES).intersection(project_names), 'Exact design-owned PP variable identities required')
    values = {name: d.GetVariableValue(name) for name in VARIABLES}
    require(all(_codec().rf_equal(value, values[name], dimension='power', quantities=q)
        for name, value in expected.items()), 'Native PP source defaults/context changed')
    raw = {name: list(getattr(module, method)()) for name, method in {
        'names': 'GetAllSources', 'modes': 'GetAllSourceModes', 'magnitudes': 'GetAllSourceMagnitudes',
        'phases': 'GetAllSourcePhases'}.items()}
    require(raw['names'] in (['P1', 'P2'], ['P2', 'P1']) and all(len(raw[k]) == 2 for k in raw)
        and all(q.integer_equal(1, v) for v in raw['modes']), 'Exact actual two-source/modal roster required')
    for port, variable in [('P1', 'postCoaxP1'), ('P2', 'postCoaxP2')]:
        index = raw['names'].index(port)
        require(raw['magnitudes'][index] == variable and _codec().rf_equal('0deg', raw['phases'][index],
            dimension='angle', quantities=q), 'Native symbolic PP source binding changed')
    post = module.GetIncludePortPostProcessing()
    require(type(post) in (bool, int) and post in (True, 1), 'Real-reference field postprocessing must remain enabled')
    return dict(schema='metaclaw.coax-lf-native-PP-sources/1', verified=True, design_PP_names=actual_pp,
        project_variable_names=project_names, actual_PP_values=values, actual_sources=raw,
        physical_powers_w=[0.5, 0.5] if common else [1., 0.], actual_postprocessing=post,
        current_EditSources_state_is_cache_binding_authority=False)


def restore_sources(hfss):
    for name, value in VARIABLES.items():
        require(hfss.variable_manager.set_variable(name, value, is_post_processing=True) is True,
            'Native PP nominal restoration failed')
    require(hfss.edit_sources({'P1:1': ('postCoaxP1', '0deg'), 'P2:1': ('postCoaxP2', '0deg')},
        include_port_post_processing=True, max_available_power=None, use_incident_voltage=False) is True,
        'Native symbolic nominal source restoration failed')
    return observe_sources(hfss)


def observe_blank(hfss,simir,output,identity):
    """Finite source-owned presence plus actual blank design/create-only lineage."""
    source(simir);path=Path(output).resolve()
    require(isinstance(identity,dict)and set(identity)=={'run_id','project_path','owned_pid','profile',
        'desktop_initial_project_names','lineage'}and identity['run_id']
        and identity['profile']==PROFILE and identity['project_path']==str(path)
        and type(identity['owned_pid'])is int and identity['owned_pid']>0
        and identity['owned_pid']==hfss.desktop_class.aedt_process_id
        and identity['desktop_initial_project_names']==[]
        and identity['lineage']=='new_owned_desktop_create_only_empty_design',
        'Exact new owned Desktop/run/project/source lineage required')
    raw=[]
    def roster(owner,method,*args):
        event=dict(method=method,arguments=list(args));raw.append(event)
        try:value=getattr(owner,method)(*args)
        except BaseException as error:
            event.update(raised_type=type(error).__name__,raised_message=str(error))
            error.native_source_diagnostic=dict(schema='metaclaw.coax-lf-blank-native-getters/2',identity=identity,raw_getters=raw)
            raise
        event.update(raw_return_type=type(value).__name__,raw_return_representation=repr(value))
        try:
            require(type(value)in(list,tuple)and all(type(v)is str and 0<len(v)<=1024 for v in value)
                and len(value)==len(set(value)),'Actual typed native blank roster required; no cached/unknown empty fallback')
        except ValueError as error:
            error.native_source_diagnostic=dict(schema='metaclaw.coax-lf-blank-native-getters/2',identity=identity,raw_getters=raw)
            raise
        return list(value)
    editor=hfss.modeler.oeditor
    objects=roster(editor,'GetMatchedObjectName','*')
    groups={name:roster(editor,'GetObjectsInGroup',name)for name in ['Solids','Sheets','Lines','Unclassified']}
    setups=roster(hfss.odesign.GetModule('AnalysisSetup'),'GetSetups')
    excitations=roster(hfss.odesign.GetModule('BoundarySetup'),'GetExcitations')
    presence_raw=dict(method='DoesNamedExpressionExists',arguments=[EXPRESSION])
    try:
        presence=hfss.odesign.GetModule('FieldsReporter').DoesNamedExpressionExists(EXPRESSION)
        presence_raw.update(raw_return_type=type(presence).__name__,raw_return_representation=repr(presence))
        require(not path.exists() and not objects and all(not v for v in groups.values())and not setups and not excitations
            and str(hfss.oproject.GetName())==path.stem
            and type(presence)in(bool,int)and presence in(False,0),
            'Actual create-only blank model/setup/excitation/source-owned-expression proof required')
    except BaseException as error:
        presence_raw.update(raised_type=type(error).__name__,raised_message=str(error))
        error.native_source_diagnostic=dict(schema='metaclaw.coax-lf-blank-native-getters/2',identity=identity,
            raw_getters=raw,source_owned_presence_getter=presence_raw)
        raise
    return dict(schema='metaclaw.coax-lf-fresh-blank/2',identity=dict(identity),object_names=objects,
        setup_names=setups,excitation_records=excitations,output_preexisted=False,
        native_object_group_names=groups,raw_native_roster_getters=raw,
        raw_source_owned_presence_getter=presence_raw,
        all_object_name_scope="Direct v242 GetMatchedObjectName('*'); includes foreign points without guessing a Points group",
        source_owned_expression_presence={EXPRESSION:presence},
        expression_scope='Finite source-owned name only; no complete/built-in expression inventory claim',
        native_project_name=str(hfss.oproject.GetName()),verified=True)


def fresh_body_ids(hfss):
    from .coax_saved_fields import _integer
    values={name:hfss.modeler.oeditor.GetObjectIDByName(name)for name in ['inner_conductor','outer_conductor']}
    parsed={name:_integer(raw,_quantities())for name,raw in values.items()}
    require(all(v>0 for v in parsed.values())and len(set(parsed.values()))==2,'Fresh unique positive native body IDs required')
    return parsed,{name:dict(native_type=type(raw).__name__,native_representation=repr(raw))for name,raw in values.items()}


def constructor_commands():
    return [('CalcStack',['clear']),('EnterQty',['SurfaceLossDensity']),('EnterSurf',['inner_conductor']),
        ('CalcOp',['Integrate']),('EnterQty',['SurfaceLossDensity']),('EnterSurf',['outer_conductor']),
        ('CalcOp',['Integrate']),('CalcOp',['+']),('AddNamedExpression',[EXPRESSION,'Fields']),('CalcStack',['clear'])]


def verify_constructor(hfss,constructor,expected_identity,project_path):
    require(isinstance(constructor,dict)and constructor.get('schema')=='metaclaw.coax-lf-recorded-constructor/2'
        and constructor.get('complete')is True and isinstance(expected_identity,dict)
        and constructor.get('identity')==expected_identity,'Complete source-bound recorded constructor required')
    identity=constructor['identity'];blank=constructor.get('fresh_blank',{})
    require(set(identity)=={'run_id','project_path','owned_pid','profile','desktop_initial_project_names','lineage'}
        and identity['run_id']and identity['project_path']==str(Path(project_path).resolve())
        and isinstance(identity['run_id'],str)and type(identity['owned_pid'])is int and identity['owned_pid']>0
        and identity['profile']==PROFILE and identity['owned_pid']==hfss.desktop_class.aedt_process_id
        and str(hfss.oproject.GetName())==Path(project_path).stem
        and identity['desktop_initial_project_names']==[]
        and identity['lineage']=='new_owned_desktop_create_only_empty_design'
        and blank.get('schema')=='metaclaw.coax-lf-fresh-blank/2'and blank.get('identity')==identity
        and blank.get('verified')is True and blank.get('output_preexisted')is False
        and all(blank.get(k)==[]for k in ['object_names','setup_names','excitation_records'])
        and blank.get('native_object_group_names')=={name:[]for name in ['Solids','Sheets','Lines','Unclassified']}
        and isinstance(blank.get('raw_native_roster_getters'),list)and len(blank['raw_native_roster_getters'])==7
        and blank.get('source_owned_expression_presence')=={EXPRESSION:False},
        'Missing/foreign/nonfresh run/project/PID/source constructor lineage')
    calls=constructor.get('calculator_calls')
    _codec().blank_getter_records(blank['raw_native_roster_getters'])
    _codec().presence_record(blank.get('raw_source_owned_presence_getter'),False)
    require(isinstance(calls,list)and len(calls)==len(constructor_commands())
        and all(row.get('completed')is True and row.get('method')==method and row.get('arguments')==args
            and isinstance(row.get('raw_return_type'),str)and isinstance(row.get('raw_return_representation'),str)
            for row,(method,args)in zip(calls,constructor_commands())),
        'Actual complete ordered calculator calls/arguments/raw returns required')
    ids,raw=fresh_body_ids(hfss)
    require(ids==constructor.get('native_body_ids')and set(constructor.get('raw_native_body_id_getters',{}))==set(ids),
        'Fresh native object IDs differ from recorded surface identities')
    for name in ids:
        raw_id=constructor['raw_native_body_id_getters'][name]
        try:literal=ast.literal_eval(raw_id['native_representation'])
        except (ValueError,SyntaxError,KeyError,TypeError)as error:
            raise ValueError('Recorded native body-ID getter representation unavailable')from error
        require(type(literal).__name__==raw_id.get('native_type')and _quantities().integer_equal(ids[name],literal),
            'Recorded native body-ID raw getter differs from actual identity')
    presence=hfss.odesign.GetModule('FieldsReporter').DoesNamedExpressionExists(EXPRESSION)
    require(type(presence)in(bool,int)and presence in(True,1)
        and constructor.get('source_owned_expression_after_presence')in(True,1),
        'Actual recorded/source-owned named expression presence proof required')
    _codec().presence_record(constructor.get('raw_source_owned_after_presence_getter'),True)
    return dict(verified=True,identity=identity,native_body_ids=ids,fresh_native_body_id_getters=raw,
        recorded_source_calls=constructor['calculator_calls'],scope='Closed fresh LF v242 constructor only',
        universal_quantity_enum_asserted=False,native_functional_accuracy_qualified=False)


def apply(hfss, simir, built):
    source(simir)
    blank=built.get('coax_lf_fresh_blank')
    require(isinstance(blank,dict)and blank.get('schema')=='metaclaw.coax-lf-fresh-blank/2'
        and blank.get('verified')is True,'Actual LF fresh-blank constructor receipt required')
    require(blank.get('identity',{}).get('owned_pid')==hfss.desktop_class.aedt_process_id
        and blank['identity'].get('profile')==PROFILE
        and blank.get('output_preexisted')is False
        and all(blank.get(k)==[]for k in ['object_names','setup_names','excitation_records'])
        and blank.get('native_object_group_names')=={name:[]for name in ['Solids','Sheets','Lines','Unclassified']}
        and isinstance(blank.get('raw_native_roster_getters'),list)and len(blank['raw_native_roster_getters'])==7
        and blank.get('source_owned_expression_presence')=={EXPRESSION:False},
        'Foreign/nonblank LF constructor receipt')
    _codec().blank_getter_records(blank['raw_native_roster_getters'])
    _codec().presence_record(blank.get('raw_source_owned_presence_getter'),False)
    materials = built['coax_material_geometry']
    objects = {v['node_id']: v for v in materials['objects']}
    require(materials.get('accepted') is True and all(objects[k]['raw_solve_inside'] == 'false'
        for k in ['inner_conductor', 'outer_conductor']), 'Original two finite-conductor surface-loss treatment required')
    require(not set(VARIABLES).intersection(list(hfss.odesign.GetVariables())
        +list(hfss.odesign.GetPostProcessingVariables())+list(hfss.oproject.GetVariables())),
        'Fresh PP identities must not overwrite another definition')
    for name, value in VARIABLES.items():
        require(hfss.variable_manager.set_variable(name, value, is_post_processing=True, overwrite=False) is True,
            'Native design PP variable creation failed')
    sources = restore_sources(hfss)
    calc = hfss.odesign.GetModule('FieldsReporter')
    ids,raw_ids=fresh_body_ids(hfss)
    constructor=dict(schema='metaclaw.coax-lf-recorded-constructor/2',identity=dict(blank['identity']),
        fresh_blank=blank,native_body_ids=ids,raw_native_body_id_getters=raw_ids,calculator_calls=[],
        complete=False,universal_quantity_enum_asserted=False,native_functional_accuracy_qualified=False)
    built['coax_lf_constructor_progress']=constructor
    def called(method,*args):
        row=dict(method=method,arguments=list(args),completed=False)
        constructor['calculator_calls'].append(row)
        try:
            result=getattr(calc,method)(*args)
        except BaseException as error:
            row.update(raised_type=type(error).__name__,raised_message=str(error));raise
        row.update(completed=True,raw_return_type=type(result).__name__,raw_return_representation=repr(result))
        return result
    called('CalcStack','clear')
    for node in ['inner_conductor', 'outer_conductor']:
        require(objects[node]['object_name'] == node, 'Named loss assignment differs from original C26 bodies')
        called('EnterQty','SurfaceLossDensity'); called('EnterSurf',node); called('CalcOp','Integrate')
    called('CalcOp','+');called('AddNamedExpression',EXPRESSION,'Fields');called('CalcStack','clear')
    presence=calc.DoesNamedExpressionExists(EXPRESSION)
    require(type(presence)in(bool,int)and presence in(True,1),'Actual source-owned named expression was not registered')
    constructor.update(complete=True,source_owned_expression_after_presence=presence,
        raw_source_owned_after_presence_getter=dict(method='DoesNamedExpressionExists',arguments=[EXPRESSION],
            raw_return_type=type(presence).__name__,raw_return_representation=repr(presence)))
    setup = hfss.get_setup(simir['studies'][0]['id'])
    # LastAdaptive is the resident/reopen comparison container. Preserve its
    # full fields explicitly; the direct sweep retains its separate old gate.
    setup.props['SaveAnyFields'] = True
    setup.props['SaveRadFieldsOnly'] = False
    require(setup.enable_adaptive_setup_multifrequency(['100MHz', '14.01GHz'], max_delta_s=1e-5) is True,
        'Pinned native multi-frequency setter refused')
    require(setup.enable_expression_cache(EXPRESSION, report_type='Fields', intrinsics=INTRINSICS,
        isconvergence=True, isrelativeconvergence=True, conv_criteria=1,
        use_cache_for_pass=True, use_cache_for_freq=True) is True, 'Pinned native expression-cache setter refused')
    return dict(schema='metaclaw.coax-lf-native-settings/2', source=policy(), source_binding=sources,
        constructor=constructor,
        native_setters_returned=True, native_saved_properties_verified=False,
        solver_execution_verified=False, physical_qualified=False)


def observe_named_expression(hfss, output,*,native_ids=None):
    """Export the actual native definition, rather than trusting a Python cache."""
    output = Path(output)
    require(not output.exists(), 'Create-only native named-expression readback required')
    hfss.odesign.GetModule('FieldsReporter').SaveNamedExpressions(str(output), [EXPRESSION], False)
    require(output.is_file() and 0 < output.stat().st_size <= 65536, 'Actual native loss definition unavailable')
    text=output.read_text(encoding='utf-8-sig')
    return validate_named_expression(text)


def validate_named_expression(text):
    return _codec().symbolic_export_definition(text)


def verify_saved_setup_records(simir, project_path, records):
    """LF-only native MultiFrequency proof; ordinary setup reader is unchanged."""
    source(simir)
    from . import setups
    from .canonical_design import file_record
    from metaclaw_core.aedt_edit.document import AedtDocument
    path=Path(project_path);raw=path.read_bytes();document=AedtDocument(raw)
    name=simir['studies'][0]['id'];nodes=setups._saved_setup_tree(raw)
    require(isinstance(records,list)and len(records)==1 and records[0].get('setup')==name
        and set(nodes)=={name},'One exact LF source/native setup required')
    record=records[0];actual=nodes[name]['properties']
    from . import coax_coupling
    normalized=coax_coupling.normalized_dual_sweeps(simir['studies'][0])
    expected_sweeps=[]
    for spec in normalized:
        expected_sweep={key:value for key,value in spec.items()if key!='valid'}
        expected_sweep['setup']=name
        if spec['sweep_type']=='Interpolating':
            expected_sweep.pop('unit')
            expected_sweep.update(closed_interpolation_policy=coax_coupling.DUAL_POLICY,
                native_range_encoding='adjacent_linear_step_endpoint_union',interpolation_tolerance_percent=.1,
                maximum_basis_solutions=16,output_points_are_direct_fullfield_solves=False)
        expected_sweeps.append(expected_sweep)
    observed_sweeps=record.get('frequency_sweeps')
    require(isinstance(observed_sweeps,list)and len(observed_sweeps)==len(expected_sweeps),
        'Complete source-bound LF sweep record roster required')
    q=_quantities()
    for observed,wanted in zip(observed_sweeps,expected_sweeps):
        require(isinstance(observed,dict)and set(observed)==set(wanted),'LF sweep source record fields differ')
        for key,value in wanted.items():
            if key=='frequencies_hz':
                matched=isinstance(observed[key],list)and len(observed[key])==len(value)and all(
                    q.quantities_equal(left,right,dimension='frequency',default_unit='Hz',allow_unit_conversion=True)
                    for left,right in zip(value,observed[key]))
            elif type(value)is bool:matched=observed[key]is value
            elif type(value)is int:matched=q.integer_equal(value,observed[key])
            elif type(value)is float:matched=q.quantities_equal(value,observed[key],dimension='dimensionless')
            else:matched=observed[key]==value
            require(matched,'LF sweep source record differs from admitted SimIR: '+key)
    expected={'Frequency':record['frequency_expression'],**record['setup_policy']['expected_props']}
    frozen=dict(Frequency='14.01GHz',MaxDeltaS=1e-5,MinimumPasses=2,MinimumConvergedPasses=2,
        MaximumPasses=12,PercentRefinement=20,BasisOrder=2,PortAccuracy=.25)
    require(set(expected)==set(frozen)and all(setups._property_matches(key,expected[key],value)
        for key,value in frozen.items()),'Original LF source S/basis/pass/port policy changed')
    require(actual.get('SolveType')=='MultiFrequency'and not {'Frequency','MaxDeltaS','MaxDeltaE'}.intersection(actual),
        'Closed native multi-frequency setup requires AdaptAt convergence, no conflicting direct metric')
    entries=_codec().adaptive_entries(document,('AnsoftProject','HFSSModel','AnalysisSetup','SolveSetups',name),quantities=_quantities())
    remaining={key:value for key,value in expected.items()if key not in {'Frequency','MaxDeltaS'}}
    require(all(setups._property_matches(key,actual.get(key),value)for key,value in remaining.items()),
        'Actual LF basis/pass/refinement/port properties differ')
    sweeps=setups._verify_saved_sweeps(record,nodes[name])
    return dict(schema='metaclaw.saved-hfss-LF-multifrequency-setup-properties/1',verified=True,
        path=str(path.resolve()),sha256=file_record(path)['sha256'],
        setups=[dict(setup=name,expected_props=expected,saved_props={key:actual.get(key)for key in remaining},
            saved_adaptive_entries=entries,direct_Frequency_MaxDeltaS_properties_fabricated=False,
            saved_convergence_properties=dict(MultipleAdaptiveFreqsSetup=entries),
            convergence_criterion_receipt=record['setup_policy'].get('convergence_criterion_receipt'),
            frequency_sweeps=sweeps,complete_source_sweep_binding_verified=True,verified=True)],
        evidence='Native repeatedAdaptAt plus all original otherprops and complete sweeps',
        native_reopen_verified=False,convergence_verified=False,source_modified=False)


def validate_cache_modes(raw):
    """Exact list/tuple identity, not a truthy cache-enabled property."""
    try:
        value = ast.literal_eval(raw)
    except (SyntaxError, ValueError) as error:
        raise ValueError('Native cache Pass/Freq roster unavailable') from error
    require(type(value) in (list,tuple) and len(value) == 2 and set(value) == {'Pass','Freq'},
        'Actual native cache must retain exactly Pass AND Freq')
    return list(value)


def verify_saved(simir, project_path, hfss, *, phase, evidence_dir,constructor=None,expected_identity=None):
    source(simir)
    require(phase in {'saved_before_reopen', 'fresh_reopen_before_analyze', 'fresh_reopen_after_analyze'},
        'Explicit actual save/reopen observation phase required')
    from .setups import _saved_setup_tree
    from .coax_curvature import _scalars
    from metaclaw_core.aedt_edit.document import AedtDocument
    q = _quantities(); path = Path(project_path); document = AedtDocument(path.read_bytes())
    setup_name = simir['studies'][0]['id']
    root = ('AnsoftProject', 'HFSSModel', 'AnalysisSetup', 'SolveSetups', setup_name)
    # Capture the independent native export before any subsequent saved-shape
    # refusal, so its actual representation survives without another solve.
    lineage=verify_constructor(hfss,constructor,expected_identity,path)
    named=observe_named_expression(hfss,Path(evidence_dir)/(phase+'-actual-loss-definition.clc'),
        native_ids=lineage['native_body_ids'])
    values = _scalars(document, root)
    require(values.get('SolveType') == 'MultiFrequency', 'Actual native multi-frequency enum required')
    require(values.get('SaveAnyFields') == 'true' and values.get('SaveRadFieldsOnly') == 'false',
        'Actual native full adaptive fields must be saved')
    from .coax_saved_fields import _direct
    direct_lines, _ = _direct(document, root)
    cache_modes = [v for v in direct_lines if re.match(r'UseCacheFor\s*(?:=|\()',v)]
    require(len(cache_modes) == 1, 'One native cache-mode roster required')
    text = cache_modes[0]
    actual_modes = validate_cache_modes(text.split('=',1)[1] if '='in text
        else '('+text[text.index('(')+1:])
    entries=_codec().adaptive_entries(document,root,quantities=q)
    cache_path = root+('ExpressionCache', 'CacheItem')
    cache = _scalars(document, cache_path)
    require(set(cache)=={'Title','Expression','Intrinsics','IsConvergence','UseRelativeConvergence',
        'MaxConvergenceDelta','MaxConvergeValue','TraceID','ReportType'},'Unknown/missing native cache source property')
    from .coax_saved_fields import _integer
    trace_id=_integer(cache['TraceID'],q)
    require(cache.get('Expression') == EXPRESSION and q.integer_equal(5,cache.get('ReportType'))
        and cache.get('Title') == EXPRESSION+'1'
        and cache.get('IsConvergence') == 'true' and q.integer_equal(1, cache.get('UseRelativeConvergence'))
        and all(q.quantities_equal(1, cache.get(k), dimension='dimensionless')
            for k in ['MaxConvergenceDelta', 'MaxConvergeValue']), 'Actual native1% relative loss-cache goal changed')
    intrinsics = check_intrinsics(cache.get('Intrinsics'), q)
    context_lines,context_children=_direct(document,cache_path)
    context=_codec().context_fingerprint(context_lines,context_children)
    native_definition=_codec().numeric_named_definition(_codec().owned_named_definition(document),
        native_ids=lineage['native_body_ids'])
    saved_pp=_codec().pp_defaults(document,quantities=q)
    # The generic saved reader still owns every original S/basis/pass/sweep gate.
    tree = _saved_setup_tree(path.read_bytes())
    require(set(tree) == {setup_name}, 'Fresh LF setup roster differs')
    sources = observe_sources(hfss)
    return dict(schema='metaclaw.coax-lf-saved-source-cache/1', verified=True, phase=phase,
        project_path=str(path.resolve()), source=policy(), actual_adaptive_entries=entries,
        actual_cache=cache, actual_intrinsics=intrinsics, actual_source_binding=sources,
        actual_cache_modes=actual_modes,
        actual_native_trace_id=trace_id,
        native_codec=_codec().SCHEMA,actual_opaque_cache_context=context,
        actual_constructor_provenance=lineage,actual_saved_numeric_definition=native_definition,
        actual_saved_design_PP=saved_pp,native_functional_accuracy_qualified=False,
        named_expression=named, cached_PyAEDT_props_used=False, physical_qualified=False)


def observe_common_scalar(hfss, solution, output):
    """The same proven C26 native average-watt scalar path, with explicit PP context."""
    root = Path(output); root.mkdir(parents=True, exist_ok=False)
    q = _quantities(); observed = None
    try:
        for name, value in COMMON.items():
            require(hfss.variable_manager.set_variable(name, value, is_post_processing=True) is True,
                'Native common PP context failed')
        sources = observe_sources(hfss, common=True)
        calc = hfss.odesign.GetModule('FieldsReporter')
        calc.CalcStack('clear'); calc.CopyNamedExprToStack(EXPRESSION)
        path = root/'native-common-copper-loss.txt'
        calc.CalculatorWrite(str(path), ['Solution:=', solution], ['Freq:=', '100MHz', 'Phase:=', '0deg'])
        calc.CalcStack('clear')
        require(path.is_file() and 0 < path.stat().st_size <= 65536, 'Native common-loss scalar absent')
        raw = [v.strip() for v in path.read_text(encoding='utf-8-sig').splitlines() if v.strip()]
        require(raw, 'Native common-loss scalar is empty')
        (root/'raw-observation.json').write_text(json.dumps(dict(source=sources, raw_scalar=raw[-1],
            solution=solution,frequency='100MHz',unit_context='SurfaceLossDensity surfaceintegral, averageSI W; no extrahalf'), indent=2))
        value = q.parse_quantity(raw[-1], default_unit='W', dimension='power')
        require(value is not None and value[0] > 0 and q.finite_numeric(value[0]*value[3])
            and value[0]*value[3] > 0, 'Finite positive common copper loss without conversion underflow required')
        observed = dict(schema='metaclaw.coax-lf-native-common-loss/1', verified=True, source=sources,
            solution=solution, frequency_hz=1e8, raw_scalar=raw[-1], average_loss_w=value[0]*value[3],
            unit_context='native-SurfaceLossDensity-surface-integral-average-SI-W', physical_qualified=False)
        (root/'observation.json').write_text(json.dumps(observed, indent=2))
        return observed
    finally:
        restored = restore_sources(hfss)
        (root/'restored-PP-source.json').write_text(json.dumps(restored, indent=2))


def saved_cache_binding(project, setup):
    """Bind advertised trace TITLE to its actual saved source EXPRESSION."""
    from metaclaw_core.aedt_edit.document import AedtDocument
    from .coax_curvature import _scalars
    document=AedtDocument(Path(project).read_bytes())
    cache=_scalars(document,('AnsoftProject','HFSSModel','AnalysisSetup','SolveSetups',setup,
        'ExpressionCache','CacheItem'))
    return validate_cache_binding(cache)


def validate_cache_binding(cache):
    q=_quantities()
    require(type(cache)is dict and set(cache)=={'Title','Expression','Intrinsics','IsConvergence','UseRelativeConvergence',
        'MaxConvergenceDelta','MaxConvergeValue','TraceID','ReportType'}
        and cache.get('Title')==EXPRESSION+'1' and cache.get('Expression')==EXPRESSION
        and cache.get('IsConvergence')=='true' and q.integer_equal(5,cache.get('ReportType'))
        and q.integer_equal(64,cache.get('TraceID')) and q.integer_equal(1,cache.get('UseRelativeConvergence'))
        and all(q.quantities_equal(1,cache.get(k),dimension='dimensionless')for k in
            ['MaxConvergenceDelta','MaxConvergeValue']),'Exact saved source-owned cache binding required')
    check_intrinsics(cache.get('Intrinsics'))
    return dict(cache)


def cache_quantities(hfss, solution, category, cache, output):
    """Report type and quantity category are separate native API arguments."""
    validate_cache_binding(cache)
    require(category in ('Expression Cache','Expression Converge'),'Closed native cache quantity category required')
    report_type='Modal Solution Data'
    categories=list(hfss.post.available_quantities_categories(report_category=report_type,
        display_type='Data Table',solution=solution))
    require(all(type(v)is str for v in categories) and len(categories)<=64 and len(set(categories))==len(categories),
        'Bounded unique native quantity categories required')
    names=list(hfss.post.available_report_quantities(report_category=report_type,
        display_type='Data Table',solution=solution,quantities_category=category)) if category in categories else []
    Path(output).write_text(json.dumps(dict(report_category=report_type,quantity_category=category,
        categories=categories,offered_quantities=names,source_cache=cache),indent=2))
    require(category in categories and all(type(v)is str for v in names) and len(names)<=4096
        and len(set(names))==len(names),'Actual closed native cache category/unique roster required')
    prefixes=['ExprCache']if category=='Expression Cache'else['ExprPctDelta','ExprPctGoal']
    expected=[p+'('+cache['Title']+')'for p in prefixes]
    require(all(names.count(v)==1 for v in expected),'Exact source-owned advertised cache wrapper unavailable')
    return expected


SI_POWER_STORAGE = dict(schema='metaclaw.coax-lf-native-si-power-storage/1',
    dimension='power', storage_unit='W', siValue=True,
    getter='HFSSv242 GetRealDataValues/GetImagDataValues(expression, True)',
    real_api='https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v242/en/Subsystems/HFSS/Subsystems/HFSS%20Scripting/Content/GetRealDataValues.htm',
    imaginary_api='https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v242/en/Subsystems/HFSS/Subsystems/HFSS%20Scripting/Content/GetImagDataValues.htm',
    expression_authority='Source-verified integral of SurfaceLossDensity over both copper conductors')


def _si_power_storage_bound(value):
    return (type(value)is dict and set(value)==set(SI_POWER_STORAGE)
        and all(type(value[k])is type(v) and value[k]==v for k,v in SI_POWER_STORAGE.items()))


def explicit_loss(raw, context, *, si_storage_context=None):
    """Blank native units are an observation, never an implicit watt authority."""
    q=_quantities();unit=raw['native_unit'];values=raw['real_values']
    require(all(q.finite_numeric(v) and v>0 for v in values),'Positive finite native loss values required')
    require(unit=='' or (type(unit)is str and bool(unit) and q.parse_quantity('1'+unit,dimension='power')is not None),
        'Unknown native loss dimension/unit')
    if si_storage_context is not None:
        require(_si_power_storage_bound(si_storage_context)
            and _si_power_storage_bound(raw.get('SI_storage_authority'))
            and raw.get('getter_siValue')is True
            and raw.get('expression')in(EXPRESSION,'ExprCache('+EXPRESSION+'1)'),
            'Exact source-owned native SI power getter authority required')
        return dict(native_values=list(values),native_unit=unit,context=context,
            observation_status='explicit_native_SI_storage',physical_unit_qualified=True,
            unit_fallback_used=False,loss_w=list(values),storage_unit='W',getter_siValue=True,
            SI_storage_authority=dict(si_storage_context))
    result=dict(native_values=list(values),native_unit=unit,context=context,
        observation_status='unqualified_missing_native_unit'if unit==''else'unit_qualified',
        physical_unit_qualified=unit!='',unit_fallback_used=False)
    if unit:
        losses=[]
        for value in values:
            parsed=q.parse_quantity(str(value)+unit,dimension='power')
            require(parsed is not None and q.finite_numeric(parsed[0]*parsed[3]) and parsed[0]*parsed[3]>0,
                'Native power conversion underflow/overflow')
            losses.append(parsed[0]*parsed[3])
        result['loss_w']=losses
    return result


def native_si_power_values(data, expression, call):
    """Pinned native SI getter; never infer watts from a missing display unit.

    Only the read-only SolutionData facade calls this with its private target.
    Native handles do not escape. Existing SolutionData owns their lifetime.
    """
    require(expression in (EXPRESSION,'ExprCache('+EXPRESSION+'1)'),
        'Only source-owned common copper power expressions admit native SI storage')
    datasets=data._original_data
    require(type(datasets)in(list,tuple) and len(datasets)==1,
        'Exactly one native SolutionData variation required for SI power')
    native=datasets[0]
    expressions=list(call('GetDataExpressions',native.GetDataExpressions))
    require(expressions==[expression],'Exact requested native power expression required')
    variables=list(call('GetDesignVariableNames',native.GetDesignVariableNames))
    require(len(variables)==len(set(variables)) and set(variables)==set(data.active_variation),
        'Native SI dataset variation roster differs')
    for name in variables:
        value=call('GetDesignVariableValue',native.GetDesignVariableValue,name,False)
        unit=call('GetDesignVariableUnits',native.GetDesignVariableUnits,name)
        require(value==data.active_variation[name] and unit==data.units_sweeps.get(name),
            'Native SI dataset variation value/unit differs')
    primary=data.primary_sweep
    axes=list(call('GetSweepNames',native.GetSweepNames))
    require(type(primary)is str and primary in axes and len(set(axes))==len(axes)
        and set(axes)==set(data.intrinsics),'Native SI dataset intrinsic roster differs')
    primary_values=None
    for axis in axes:
        unit=call('GetSweepUnits',native.GetSweepUnits,axis)
        values=list(call('GetSweepValues',native.GetSweepValues,axis,False))
        require(unit==data.units_sweeps.get(axis) and values==list(data.intrinsics[axis])
            and 0<len(values)<=12 and (axis==primary or len(values)==1),
            'Native SI dataset axis/unit differs or has extra varying coordinates')
        if axis==primary:primary_values=values
    unit=call('GetDataUnits',native.GetDataUnits,expression)
    require(type(unit)is str and unit==data.units_data.get(expression)
        and (unit=='' or _quantities().parse_quantity('1'+unit,dimension='power')is not None),
        'Native SI power unit metadata absent or contradictory')
    complex_data=call('IsDataComplex',native.IsDataComplex,expression)
    require(type(complex_data)is bool,'Actual native complex classification required')
    real=list(call('GetRealDataValues',native.GetRealDataValues,expression,True))
    imaginary=(list(call('GetImagDataValues',native.GetImagDataValues,expression,True))
        if complex_data else [0.]*len(real))
    require(len(real)==len(imaginary)==len(primary_values),
        'Native SI power values and exact primary axis differ')
    return dict(expression=expression,native_unit=unit,pass_values=primary_values,
        real_values=real,imaginary_values=imaginary,getter_siValue=True,
        native_IsDataComplex=complex_data,imaginary_values_native=complex_data,
        SI_storage_authority=dict(SI_POWER_STORAGE))


def observe_adaptive_cache(hfss, simir, output, *, cache_binding=None):
    """Retain native per-pass cache/delta/goal reports before validation.

    No cache trace is guessed from a report title: exact offered quantities are
    discovered and retained. Unknown native units or shapes refuse admission.
    """
    source(simir)
    q = _quantities(); root = Path(output); root.mkdir(parents=True, exist_ok=False)
    post=hfss.osolution.GetIncludePortPostProcessing()
    require(type(post)in(bool,int)and post in(True,1),'Actual cache-query port postprocessing required')
    solution = simir['studies'][0]['id']+' : AdaptivePass'
    cache=validate_cache_binding(cache_binding)if cache_binding is not None else saved_cache_binding(
        hfss.project_file,simir['studies'][0]['id'])
    ledger = []
    def trace(category, prefix):
        offered = cache_quantities(hfss,solution,category,cache,root/(category.replace(' ','-')+'-'+prefix+'-categories.json'))
        ledger.append(dict(category=category, solution=solution, offered_quantities=offered))
        (root/'raw-report-discovery.json').write_text(json.dumps(ledger, indent=2))
        selected_names = [name for name in offered if name==prefix+'('+cache['Title']+')']
        require(len(selected_names) == 1, 'Exact unique native cache/report quantity unavailable')
        name = selected_names[0]
        data = hfss.post.get_solution_data(expressions=name, setup_sweep_name=solution,
            report_category='Modal Solution Data', primary_sweep_variable='Pass',
            variations={'Pass': ['All'], 'Freq': ['100MHz'],
                'postCoaxP1': ['0.5W'], 'postCoaxP2': ['0.5W']})
        require(data is not None and data is not False, 'Native per-pass expression data unavailable')
        raw = expression_values(data,name,root/(category.replace(' ','-')+'-'+name.split('(')[0]+'.json'))
        raw.update(category=category,solution=solution,exact_common_intrinsic_context=INTRINSICS)
        raw['native_context'] = observe_report_context(data, {'Freq': ('100MHz','frequency'),
            **{k:(v,'power')for k,v in COMMON.items()}},
            root/(category.replace(' ','-')+'-'+name.split('(')[0]+'-context.json'))
        require(data.primary_sweep=='Pass' and data.units_sweeps.get('Pass')in('','1','dimensionless')
            and set(data.intrinsics)|set(data.active_variation)=={'Pass','Freq',*COMMON},
            'Actual native Pass axis/complete modal context required')
        require(len(raw['pass_values']) == len(raw['real_values']) == len(raw['imaginary_values'])
            and 2 <= len(raw['pass_values']) <= 12
            and (all(q.integer_equal(i+1,v)for i,v in enumerate(raw['pass_values']))
                or all(q.integer_equal(i+2,v)for i,v in enumerate(raw['pass_values'])))
            and all(q.quantities_equal(0,v,dimension='dimensionless')for v in raw['imaginary_values']),
            'Complete real scalar expression values for every adaptive pass required')
        return raw
    loss = trace('Expression Cache', 'ExprCache')
    delta = trace('Expression Converge', 'ExprPctDelta')
    goal = trace('Expression Converge', 'ExprPctGoal')
    count=len(loss['pass_values'])
    require(count>=3 and all(q.integer_equal(i+1,v)for i,v in enumerate(loss['pass_values']))
        and all(v['pass_values'] in (loss['pass_values'],loss['pass_values'][1:])for v in [delta,goal]),
        'Retain every native loss pass and every comparison; only undefined first comparison may be absent')
    require(loss['native_unit'] in ('W','mW','uW','nW','pW'), 'Explicit native loss report power unit required; blank remains unqualified')
    losses = []
    for raw in loss['real_values']:
        parsed = q.parse_quantity(str(raw)+loss['native_unit'], dimension='power')
        require(parsed is not None and parsed[0] > 0, 'Positive finite native average loss required')
        value = parsed[0]*parsed[3]
        require(q.finite_numeric(value) and value > 0, 'Native loss unit conversion underflow/overflow')
        losses.append(value)
    # With UseRelativeConvergence=1 the native report is a percentage-number
    # context. No unsupported percent suffix is silently stripped or converted.
    require(delta['native_unit'] == goal['native_unit'] == '',
        'Unknown native relative-convergence storage unit; no inferred conversion')
    require(all(q.quantities_equal(1,v,dimension='dimensionless')for v in goal['real_values']),
        'Native expression convergence goal differs from frozen1%')
    parsed_delta=[]
    undefined_first=False
    for pass_id,value in zip(delta['pass_values'],delta['real_values']):
        # The first relative comparison is undefined. Preserve its native null/
        # NaN representation if supplied; never manufacture Pass1=0.
        if q.integer_equal(1,pass_id) and (value is None or (isinstance(value,float) and math.isnan(value))):
            parsed_delta.append(None);undefined_first=True
        else:
            parsed=q.parse_quantity(value,dimension='dimensionless')
            require(parsed is not None and parsed[0]>=0,'Finite nonnegative native expression comparisons required')
            parsed_delta.append(parsed)
    require(all(v is not None for v in parsed_delta[-2:]),'Both final native comparisons must be defined')
    converged = all(v[0] <= 1 for v in parsed_delta[-2:])
    result = dict(schema='metaclaw.coax-lf-native-expression-history/1', complete_native_pass_history=True,
        native_average_losses_w=losses,native_loss_pass_ids=loss['pass_values'],
        native_comparison_pass_ids=delta['pass_values'],
        native_relative_delta_percent=[None if v is None else v[0]for v in parsed_delta],
        first_comparison_absent=delta['pass_values']==loss['pass_values'][1:],
        first_comparison_explicitly_undefined=undefined_first,first_comparison_zero_fabricated=False,
        final_cached_loss_w=losses[-1], two_final_native_expression_goals_satisfied=converged,
        frozen_relative_goal_percent=1, source_context=policy(), physical_qualified=False)
    result['actual_native_contexts']={name:value['native_context']for name,value in [('loss',loss),('delta',delta),('goal',goal)]}
    result['native_loss_unit']=loss['native_unit']
    result['saved_cache_binding']=cache
    result['actual_include_port_post_processing']=post
    (root/'history.json').write_text(json.dumps(result,indent=2))
    require(converged, 'Native common-loss expression did not converge for both final passes')
    return result


def expression_values(data, expression, output):
    """Pinned1.0.1 get_expression_data surface; raw real data survives imag refusal."""
    path=Path(output)
    retained=dict(expression=expression,native_unit=data.units_data.get(expression),
        getter='SolutionData.get_expression_data(formula,convert_to_SI=False)',
        real_getter_observed=False,imaginary_getter_observed=False)
    try:
        real=data.get_expression_data(expression,formula='real',convert_to_SI=False)
        retained.update(real_getter_type=type(real).__name__,real_getter_repr=repr(real),real_getter_observed=True)
        path.write_text(json.dumps(retained,indent=2))
        require(type(real)in(tuple,list)and len(real)==2,'Actual native real axes/value tuple required')
        passes=list(real[0]);values=list(real[1])
        retained.update(pass_representations=[repr(v)for v in passes],
            real_representations=[repr(v)for v in values])
        path.write_text(json.dumps(retained,indent=2))
        imag=data.get_expression_data(expression,formula='imag',convert_to_SI=False)
        retained.update(imaginary_getter_type=type(imag).__name__,imaginary_getter_repr=repr(imag),imaginary_getter_observed=True)
        path.write_text(json.dumps(retained,indent=2))
        require(type(imag)in(tuple,list)and len(imag)==2,'Actual native imaginary axes/value tuple required; no guessed zeros')
        ipasses=list(imag[0]);ivalues=list(imag[1])
        require(passes==ipasses,'Actual real/imag native pass identities differ')
        return dict(expression=expression,native_unit=retained['native_unit'],pass_values=passes,
            real_values=values,imaginary_values=ivalues)
    except BaseException as error:
        retained['getter_failure']=dict(type=type(error).__name__,message=str(error))
        path.write_text(json.dumps(retained,indent=2))
        raise


def report_quantities(hfss, category, solution, output):
    """Pinned default getter returns only its first category; enumerate the real union."""
    categories=list(hfss.post.available_quantities_categories(report_category=category,
        display_type='Data Table',solution=solution))
    require(len(categories)<=64 and len(set(categories))==len(categories),'Bounded unique native quantity categories required')
    rows=[];all_names=[]
    for item in categories:
        names=list(hfss.post.available_report_quantities(report_category=category,
            display_type='Data Table',solution=solution,quantities_category=item))
        require(len(names)<=4096 and all(isinstance(v,str)for v in names),'Bounded actual native quantity roster required')
        rows.append(dict(quantity_category=item,quantities=names));all_names.extend(names)
        Path(output).write_text(json.dumps(dict(report_category=category,solution=solution,rows=rows),indent=2))
    return all_names


def observe_report_context(data, expected, output):
    """Actual report axes/units are required; request arguments alone do not bind data."""
    q = _quantities()
    axes = {k:list(v)for k,v in data.intrinsics.items()}
    variation = dict(data.active_variation)
    units = dict(data.units_sweeps)
    retained = dict(intrinsics={k:[repr(v)for v in values]for k,values in axes.items()},
        active_variation={k:repr(v)for k,v in variation.items()}, native_units=units,
        expected_physical_context=expected)
    Path(output).write_text(json.dumps(retained,indent=2,allow_nan=False))
    physical={}
    for key,(value,dimension) in expected.items():
        require((key in axes) != (key in variation), 'One actual native report context for '+key+' required')
        raw = axes[key] if key in axes else [variation[key]]
        require(len(raw)==1, 'Native report contains missing/extra '+key+' contexts')
        actual = raw[0]
        if isinstance(actual,(int,float)) and not isinstance(actual,bool):
            require(isinstance(units.get(key),str) and units[key], 'Actual native report unit for '+key+' required')
            actual = str(actual)+units[key]
        matched=(_codec().rf_equal(value,actual,dimension=dimension,quantities=q)
            if dimension in {'power','angle'}else q.quantities_equal(value,actual,dimension=dimension,allow_unit_conversion=True))
        require(matched,
            'Actual native report '+key+' context differs')
        physical[key]=actual
    retained['verified_native_physical_literals']=physical
    retained['native_context_verified']=True
    Path(output).write_text(json.dumps(retained,indent=2,allow_nan=False))
    return retained


def common_scalar_consistency(state,reopened,reference):
    """Bind the frozen scalar gate to actual cache/source/calculator observations."""
    cache=state['native_expression_cache'];cached_context=cache['actual_native_contexts']['loss']
    require(cached_context.get('native_context_verified')is True
        and type(cache.get('actual_include_port_post_processing'))in(bool,int)
        and cache['actual_include_port_post_processing']in(True,1),'Actual native cache source context required')
    cc=dict(cached_context['verified_native_physical_literals'],IncludePortPostProcessing=True)
    if 'Phase'not in cc:
        # Modal cache reports have no field Phase axis. Its physical calculator
        # context comes from the separately read, exact saved CacheItem only.
        binding=validate_cache_binding(cache.get('saved_cache_binding'))
        intrinsics=check_intrinsics(binding['Intrinsics'])
        cc['Phase']=intrinsics['Phase']
    def pp_context(observation):
        require(observation['verified']is True and observation['frequency_hz']==1e8,'Exact native100MHz scalar required')
        source=observation['source'];actual=source['actual_sources'];names=actual['names']
        require(source['verified']is True and source['actual_postprocessing']in(True,1)
            and set(names)=={'P1','P2'},'Actual native PP source readback required')
        first=actual['phases'][names.index('P1')];second=actual['phases'][names.index('P2')]
        require(_codec().rf_equal(first,second,dimension='angle',quantities=_quantities()),'Actual source phases differ')
        return dict(Freq='100MHz',Phase=first,**source['actual_PP_values'],IncludePortPostProcessing=True)
    resident=state['resident_loss_before_backend_save'];fresh=reopened['fresh_reopen_loss']
    rows=reference['rows'];matched=[row for row in rows if row['frequency_hz']==1e8]
    require(len(matched)==1,'Complete unique direct100MHz common scalar required')
    common=matched[0]['measurements']['common'];raw=common['raw'];source=raw['source'];actual=source['actual'];names=actual['names']
    require(source['verified']is True and source['actual_include_port_post_processing']in(True,1)
        and set(names)=={'P1','P2'},'Actual direct common source/unit evidence required')
    context=dict(Freq='100MHz',Phase=actual['phases'][names.index('P1')],
        postCoaxP1=actual['magnitudes'][names.index('P1')],postCoaxP2=actual['magnitudes'][names.index('P2')],
        IncludePortPostProcessing=True)
    require(_codec().rf_equal(context['Phase'],actual['phases'][names.index('P2')],
        dimension='angle',quantities=_quantities()),'Actual direct common phases differ')
    records=[dict(name='cached_final',value=str(cache['final_cached_loss_w'])+'W',context=cc,
        actual_source_and_unit_evidence=cache),dict(name='resident_pre_save',value=str(resident['average_loss_w'])+'W',
        context=pp_context(resident),actual_source_and_unit_evidence=resident),
        dict(name='fresh_reopen',value=str(fresh['average_loss_w'])+'W',context=pp_context(fresh),actual_source_and_unit_evidence=fresh),
        dict(name='direct_common_100MHz',value=str(common['loss']['total_loss_w'])+'W',context=context,
            actual_source_and_unit_evidence=raw)]
    return _codec().scalar_consistency(records,quantities=_quantities())


def observe_frequency_convergence(hfss, simir, output):
    """Per-frequency Max.DeltaS histories; a global maximum is never substituted."""
    source(simir);q=_quantities();root=Path(output);root.mkdir(parents=True,exist_ok=False)
    solution=simir['studies'][0]['id']+' : AdaptivePass'
    categories=list(hfss.post.available_report_types)
    require(len(categories)<=32 and len(set(categories))==len(categories),'Bounded native report categories required')
    discovery=[]
    for category in categories:
        offered=report_quantities(hfss,category,solution,root/('category-'+str(len(discovery))+'.json'))
        discovery.append(dict(category=category,offered_quantities=list(offered)if offered else []))
        (root/'raw-discovery.json').write_text(json.dumps(dict(solution=solution,rows=discovery),indent=2))
    matches=[v['category']for v in discovery if v['offered_quantities'].count('Max.DeltaS')==1]
    require(len(matches)==1,'One actual offered per-frequency Max.DeltaS report category required')
    category=matches[0]
    rows=[]
    for index,frequency in enumerate(['100MHz','14.01GHz']):
        data=hfss.post.get_solution_data(expressions='Max.DeltaS',setup_sweep_name=solution,
            report_category=category,primary_sweep_variable='Pass',
            variations={'Pass':['All'],'Freq':[frequency]})
        require(data is not None and data is not False,'Actual per-frequency adaptive history unavailable')
        values=expression_values(data,'Max.DeltaS',root/('f'+str(index)+'-raw.json'))
        passes=values['pass_values'];real=values['real_values'];imag=values['imaginary_values'];unit=values['native_unit']
        context=observe_report_context(data,{'Freq':(frequency,'frequency')},root/('f'+str(index)+'-context.json'))
        require(len(passes)==len(real)==len(imag) and 3<=len(passes)<=12
            and all(q.integer_equal(i+1,v)for i,v in enumerate(passes))
            and all(q.quantities_equal(0,v,dimension='dimensionless')for v in imag) and unit=='',
            'Complete real dimensionless native adaptive pass history required')
        parsed=[q.parse_quantity(v,dimension='dimensionless')for v in real]
        require(all(v is not None and v[0]>=0 for v in parsed),'Finite nonnegative native DeltaS required')
        accepted=all(v[0]<=1e-5 for v in parsed[-2:])
        rows.append(dict(frequency=frequency,passes=passes,maximum_delta_s=[v[0]for v in parsed],
            final_two_passes_accepted=accepted,actual_native_context=context))
    require(rows[0]['passes']==rows[1]['passes'],'Both adaptive frequencies must share complete pass identities')
    result=dict(rows=rows,accepted=all(v['final_two_passes_accepted']for v in rows),global_curve_substituted=False)
    (root/'history.json').write_text(json.dumps(result,indent=2))
    require(result['accepted'],'Both final native passes must satisfy DeltaS at each adaptive frequency')
    return result


@contextmanager
def after_analyze_observer(hfss, *, observer):
    """Exact instance-local observation before backendSave; never change native success."""
    had_override = 'analyze_setup' in hfss.__dict__
    override = hfss.__dict__.get('analyze_setup')
    original = hfss.analyze_setup
    calls = 0
    attempts = 0
    receipt = dict(original_native_call_count=0, original_native_returned_true=False,
        mandatory_observations_accepted=False)
    def observed(*args, **kwargs):
        nonlocal calls,attempts
        attempts += 1
        require(attempts == 1, 'One original native Analyze call only')
        calls += 1
        receipt['original_native_call_count'] = calls
        result = original(*args, **kwargs)
        if result is True:
            receipt['original_native_returned_true'] = True
            require(observer() is True, 'Mandatory LF postAnalyze observation refused')
            receipt['mandatory_observations_accepted'] = True
        return result
    hfss.analyze_setup = observed
    try:
        yield receipt
        require(calls == attempts == 1, 'One genuine original Analyze call is mandatory on normal exit')
    finally:
        if had_override:
            hfss.analyze_setup = override
        else:
            hfss.__dict__.pop('analyze_setup', None)

