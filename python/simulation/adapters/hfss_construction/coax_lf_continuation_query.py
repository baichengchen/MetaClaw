"""LF continuation /3: exact native families, errors and controlled PP values.

Historical query acceptance is not evidence of error-free numeric provenance.
No report wrapper adds axes or silently changes the requested family here.
"""
from contextlib import contextmanager
from pathlib import Path
import math
import sys
from . import coax_lf_expression as lf, coax_lf_checkpoint_run as old
from . import coax_lf_continuation_floor as floor, quantities as q

require=old.checkpoint.require
write=old.write
NOMINAL=dict(lf.VARIABLES)
SCHEMA='metaclaw.coax-lf-exact-native-query/1'
EXPRESSIONS=frozenset(['S(1,1)','S(1,2)','S(2,1)','S(2,2)',lf.EXPRESSION,
    'ExprCache('+lf.EXPRESSION+'1)','ExprPctDelta('+lf.EXPRESSION+'1)',
    'ExprPctGoal('+lf.EXPRESSION+'1)','Max.DeltaS'])


@contextmanager
def error_fence(hfss,backend,root):
    """Both raw snapshots survive failure; query errors never become baseline."""
    root=Path(root);root.mkdir(exist_ok=False)
    evidence=dict(schema='metaclaw.coax-lf-native-query-error-fence/1',accepted=False)
    primary=None
    try:
        before=backend.solver_error_message_snapshot(hfss)
        require(type(before)is list and all(type(v)is str for v in before),'Typed native BEFORE errors required')
        evidence['before']=before;write(root/'before.json',evidence)
        yield evidence
    except BaseException as error:
        primary=error;evidence['operation_failure']=dict(type=type(error).__name__,message=str(error))
        raise
    finally:
        failure=None
        try:
            after=backend.solver_error_message_snapshot(hfss)
            require(type(after)is list and all(type(v)is str for v in after),'Typed native AFTER errors required')
            evidence['after']=after
            require('before'in evidence,'Native BEFORE snapshot was unavailable')
            delta=backend.solver_message_delta(evidence['before'],after)
            require(type(delta)is list and all(type(v)is str for v in delta),'Typed native error delta required')
            evidence['fresh_errors']=delta
            require(not delta,'Fresh native errors forbid LF query admission')
            evidence['accepted']=primary is None
        except BaseException as error:
            evidence['fence_failure']=dict(type=type(error).__name__,message=str(error));failure=error
        try:write(root/'terminal.json',evidence)
        except BaseException as error:
            if failure is None:failure=error
            else:failure.add_note('Fence terminal retention: '+str(error))
        if failure is not None:
            if primary is not None:primary.add_note('Native AFTER error fence: '+str(failure))
            else:raise failure


class NativeData:
    """One native dataset; only a fixed getter surface, never a public handle."""
    def __init__(self,native,expression,primary,ledger):
        self._original_data=[native];self._native=native;self._ledger=ledger
        self._expression=expression;self.primary_sweep=primary;self._closed=False
        try:
            expressions=self.call('GetDataExpressions')
            require(type(expressions)in(list,tuple)and list(expressions)==[expression],'Exact native expression roster required')
            names=self.call('GetDesignVariableNames');axes=self.call('GetSweepNames')
            for values in(names,axes):
                require(type(values)in(list,tuple)and len(values)<=16 and len(values)==len(set(values))
                    and all(type(v)is str and v for v in values),'Typed unique bounded dataset names required')
            require(not set(names).intersection(axes),'Ambiguous native variable/axis roster')
            self.active_variation={name:self.call('GetDesignVariableValue',name,False)for name in names}
            self.intrinsics={name:self.call('GetSweepValues',name,False)for name in axes}
            self.units_sweeps={name:self.call('GetDesignVariableUnits',name)for name in names}
            self.units_sweeps.update({name:self.call('GetSweepUnits',name)for name in axes})
            require(primary in axes and all(type(v)in(list,tuple)and 0<len(v)<=12 for v in self.intrinsics.values()),
                'Bounded native primary coordinates required')
            require(all(type(v)is str for v in self.units_sweeps.values()),'Actual native unit strings required')
            self.units_data={expression:self.call('GetDataUnits',expression)}
        except BaseException as error:
            try:self.close()
            except BaseException as secondary:error.add_note('Native data release: '+str(secondary))
            raise
    def call(self,name,*args):
        require(not self._closed,'Released native dataset cannot be reused')
        require(name in {'GetDataExpressions','GetDesignVariableNames','GetDesignVariableValue',
            'GetDesignVariableUnits','GetSweepNames','GetSweepValues','GetSweepUnits','GetDataUnits',
            'IsDataComplex','GetRealDataValues','GetImagDataValues','ReleaseData'},'Closed native data getter required')
        row=dict(method=name,arguments=[repr(v)for v in args]);self._ledger.append(row)
        try:
            value=getattr(self._native,name)(*args)
            row.update(return_type=type(value).__name__,raw_return=repr(value),completed=True)
            return value
        except BaseException as error:
            row.update(error_type=type(error).__name__,message=str(error));raise
    def get_expression_data(self,expression,*,formula,convert_to_SI):
        require(expression==self._expression and formula in('real','imag')and convert_to_SI is False,
            'Exact native scalar/percentage-number storage query required')
        complex_data=self.call('IsDataComplex',expression)
        require(type(complex_data)is bool,'Native complex classification required')
        values=(self.call('GetRealDataValues',expression,False)if formula=='real'else
            self.call('GetImagDataValues',expression,False)if complex_data else
            [0.]*len(self.intrinsics[self.primary_sweep]))
        require(type(values)in(list,tuple),'Typed native result vector required')
        return list(self.intrinsics[self.primary_sweep]),list(values)
    def get_power_expression_si(self,expression):
        def call(name,method,*args):return self.call(name,*args)
        return lf.native_si_power_values(self,expression,call)
    def close(self):
        if not self._closed:
            self.call('ReleaseData');self._closed=True


def acquire(hfss,expression,category,solution,primary,variables,ledger,*,common=False):
    """Literal finite native transport; request and returned contexts stay distinct."""
    require(expression in EXPRESSIONS and category in('Modal Solution Data','Fields')
        and solution.replace(' : ',':')in('coax_full_network:LastAdaptive','coax_full_network:AdaptivePass')
        and primary in('Freq','Pass'),'Unknown native LF report request')
    compact=solution.replace(' : ',':')
    require((category=='Fields'and expression==lf.EXPRESSION and primary=='Freq'
            and compact.endswith(':LastAdaptive')and common)
        or(category=='Modal Solution Data'and not common and
            ((expression.startswith('S(')and primary=='Freq'and compact.endswith(':LastAdaptive'))
             or(expression not in(lf.EXPRESSION,)and not expression.startswith('S(')
                and primary=='Pass'and compact.endswith(':AdaptivePass')))),
        'Expression/category/solution/context combination is outside finite LF roster')
    require(type(variables)is dict and set(variables)==({'Freq','Phase',*NOMINAL}if category=='Fields'
        else {'Freq',*NOMINAL}|({'Pass'}if primary=='Pass'else set())),
        'Exact native family roster required; no auto Phase')
    require(variables['Freq']in(['100MHz'],['14.01GHz'])
        and (primary!='Pass'or variables.get('Pass')==['All'])
        and (category!='Fields'or variables['Phase']==['0deg']), 'Exact finite axes required')
    require(expression=='Max.DeltaS'or primary!='Pass'or variables['Freq']==['100MHz'],
        'Common loss cache histories are exactly100MHz')
    require(category!='Fields'or variables['Freq']==['100MHz'],'Common native scalar is exactly100MHz')
    wanted=lf.COMMON if common else NOMINAL
    for name,value in wanted.items():
        require(variables[name]==[value],'Native request PP context differs')
    families=[]
    for name,values in variables.items():
        families.extend([name+':=', ['Nominal']if common and name in NOMINAL else list(values)])
    context=[]if category=='Fields'else ['Domain:=','Sweep']
    arguments=[category,solution,context,families,[expression]]
    row=dict(method='GetSolutionDataPerVariation',arguments=arguments,common_current_PP=common,
        requested_evaluation_PP=wanted.copy(),actual_native_arguments_captured=True)
    ledger.append(row)
    try:
        raw=hfss.odesign.GetModule('ReportSetup').GetSolutionDataPerVariation(*arguments)
        row.update(return_type=type(raw).__name__,raw_return=repr(raw))
        require(isinstance(raw,(list,tuple))and len(raw)==1,'Exactly one native returned variation required')
        return NativeData(raw[0],expression,primary,ledger)
    except BaseException as error:
        row.update(error_type=type(error).__name__,message=str(error));raise


def controlled_common_scalar(hfss,project,root,*,backend,run_id):
    """Explicit supported PP setters, TrueSI query, exact restoration and bytes."""
    from .coax_lf_continuation_run import reopened_identity
    root=Path(root);root.mkdir(exist_ok=False);ledger=[];evidence=dict(verified=False,run_id=run_id)
    data=None
    fence=None
    try:
        with error_fence(hfss,backend,root/'native-errors')as fence:
            evidence['before_source']=lf.observe_sources(hfss)
            identity=reopened_identity(hfss,project,owned_pid=hfss.desktop_class.aedt_process_id,
                port=hfss.desktop_class.port,output=root/'owned-project-before.json')
            sync=floor.resident_synchronization(project,identity,owned_pid=hfss.desktop_class.aedt_process_id,
                port=hfss.desktop_class.port,output=root/'sync-before.json')
            rows=floor.snapshot_results(project,root/'durable-before',resident_proof=sync)
            public=Path(project).parent/'CanonicalDesign.aedtresults/HFSSDesign1.asol'
            require(0<public.stat().st_size<=1024*1024,'Complete public ASOL prefix required')
            (root/'public-ASOL-before.native').open('xb').write(public.read_bytes())
            try:
                for name,value in lf.COMMON.items():
                    row=dict(method='set_variable',name=name,value=value,is_post_processing=True);ledger.append(row)
                    returned=hfss.variable_manager.set_variable(name,value,is_post_processing=True)
                    row.update(raw_return=repr(returned),return_type=type(returned).__name__)
                    require(returned is True,'Existing PP common setter failed')
                source=lf.observe_sources(hfss,common=True)
                variables={'Freq':['100MHz'],'Phase':['0deg'],**{k:[v]for k,v in lf.COMMON.items()}}
                data=acquire(hfss,lf.EXPRESSION,'Fields','coax_full_network : LastAdaptive','Freq',variables,ledger,common=True)
                raw=data.get_power_expression_si(lf.EXPRESSION)
                write(root/'all-native-values.json',dict(raw_representations=repr(raw),source=source))
                context=lf.observe_report_context(data,{'Freq':('100MHz','frequency'),'Phase':('0deg','angle'),
                    **{k:(v,'power')for k,v in lf.COMMON.items()}},root/'actual-context.json')
                require(set(data.intrinsics)|set(data.active_variation)=={'Freq','Phase',*NOMINAL}
                    and data.primary_sweep=='Freq'and len(raw['pass_values'])==1
                    and q.quantities_equal('100MHz',raw['pass_values'][0],dimension='frequency',
                        default_unit=data.units_sweeps['Freq'],allow_unit_conversion=True)
                    and raw['imaginary_values']==[0],'Exact common native coordinate/value required')
                value=lf.explicit_loss(raw,context,si_storage_context=lf.SI_POWER_STORAGE)
                evidence.update(value,verified=True,source=source,frequency_hz=1e8,
                    average_loss_w=value['loss_w'][0],PP_setters_called=True,
                    saved_cache_context_is_separate=True)
            finally:
                primary=sys.exc_info()[1];failures=[]
                if data is not None:
                    try:data.close()
                    except BaseException as error:failures.append(error)
                for name,value in NOMINAL.items():
                    try:
                        row=dict(method='set_variable',name=name,value=value,is_post_processing=True,restore=True);ledger.append(row)
                        returned=hfss.variable_manager.set_variable(name,value,is_post_processing=True)
                        row.update(raw_return=repr(returned),return_type=type(returned).__name__)
                        require(returned is True,'Existing PP nominal restoration failed')
                    except BaseException as error:failures.append(error)
                try:
                    evidence['restored_source']=lf.observe_sources(hfss)
                    identity=reopened_identity(hfss,project,owned_pid=hfss.desktop_class.aedt_process_id,
                        port=hfss.desktop_class.port,output=root/'owned-project-after.json')
                    sync=floor.resident_synchronization(project,identity,owned_pid=hfss.desktop_class.aedt_process_id,
                        port=hfss.desktop_class.port,output=root/'sync-after.json')
                    evidence['durable_prefix_and_mesh']=floor.verify_snapshot(project,root/'durable-before',rows,resident_proof=sync)
                    floor._same_files(public,root/'public-ASOL-before.native')
                    evidence['public_ASOL_prefix']=dict(verified=True,comparison='whole exact direct bytes',
                        selected_byte_exclusion_explicit=True,unknown_metadata_drift_admitted=False)
                except BaseException as error:failures.append(error)
                evidence['restoration_failures']=[dict(type=type(v).__name__,message=str(v))for v in failures]
                evidence['verified']=evidence['verified']and not failures
                write(root/'native-calls.json',ledger);write(root/'acquisition-subproofs.json',dict(verified=False,final_error_fence_pending=True,completed_subproofs=evidence.copy()))
                if failures:
                    if primary is not None:
                        for failure in failures:primary.add_note('Common PP restoration/proof: '+str(failure))
                    else:raise failures[0]
        evidence['native_error_fence_verified']=fence['accepted']
        evidence['native_error_fence']=fence
        require(evidence['verified']and fence['accepted'],'Complete common acquisition/fence required')
        write(root/'accepted-acquisition.json',evidence)
        return evidence
    except BaseException as error:
        evidence.update(verified=False,failure=dict(type=type(error).__name__,message=str(error)))
        if fence is not None:evidence['native_error_fence']=fence
        raise
    finally:write(root/'acquisition.json',evidence)



class DirectPost:
    def __init__(self,app,ledger):self.app=app;self.ledger=ledger;self.datasets=[]
    def __getattr__(self,name):
        require(name in {'available_report_types','available_quantities_categories','available_report_quantities'},
            'Only bounded native report discovery is delegated')
        return getattr(self.app.post,name)
    def get_solution_data(self,**kwargs):
        require(set(kwargs)=={'expressions','setup_sweep_name','report_category','primary_sweep_variable','variations'},
            'Exact fixed native query keyword roster required')
        data=acquire(self.app,kwargs['expressions'],kwargs['report_category'],kwargs['setup_sweep_name'],
            kwargs['primary_sweep_variable'],kwargs['variations'],self.ledger)
        self.datasets.append(data);return data
    def close_data(self):
        errors=[]
        for data in self.datasets:
            try:data.close()
            except BaseException as error:errors.append(error)
        if errors:raise errors[0]


class DirectApp:
    def __init__(self,app,ledger):self._app=app;self.post=DirectPost(app,ledger)
    def __getattr__(self,name):return getattr(self._app,name)


# Confined inherited gates; tests bind these exact source transformations.
checkpoint=old.checkpoint
ObservationApp=old.ObservationApp
ReadOnlyNative=old.ReadOnlyNative
strings=old.strings
positive=old.positive
validate_physical_nominal=old.validate_physical_nominal
observe_mesh=old.observe_mesh
observe_mesh_v2=old.observe_mesh_v2
_profile=old._profile
completed_pass_padding_context=old.completed_pass_padding_context
normalize_completed_pass_padding=old.normalize_completed_pass_padding
def report(hfss, expression, category, solution, root, *, frequency, passes=False,
        observation_version=1, padding_context_provider=None, ledger=None):
    """Explicit report contexts, no PP-variable/EditSources mutation."""
    variables = {'Freq':[frequency], 'Phase':['0deg'], **{k:[v] for k,v in NOMINAL.items()}}
    modal=observation_version in(2,3) and category=='Modal Solution Data'
    if modal:variables.pop('Phase')
    if passes:
        variables['Pass'] = ['All']
    data=acquire(hfss,expression,category,solution,'Pass'if passes else'Freq',variables,ledger)
    try:
        checkpoint.require(data is not None and data is not False, 'Actual native report data unavailable')
        primary = getattr(data,'primary_sweep',None)
        units = dict(data.units_sweeps)
        expected_primary='Pass' if passes else 'Freq'
        metadata=dict(actual_primary_sweep=repr(primary),native_sweep_units={k:repr(v)for k,v in units.items()},
            expected_primary=expected_primary,expected_frequency=frequency)
        write(root/(expression.replace('.', '-')+'-primary-metadata.json'),metadata)
        if observation_version==3 and expression in (lf.EXPRESSION,'ExprCache('+lf.EXPRESSION+'1)'):
            raw=data.get_power_expression_si(expression)
            write(root/(expression.replace('.', '-')+'-raw.json'),dict(expression=expression,
                native_unit=raw['native_unit'],getter_siValue=True,SI_storage_authority=raw['SI_storage_authority'],
                pass_representations=[repr(v)for v in raw['pass_values']],
                real_representations=[repr(v)for v in raw['real_values']],
                imaginary_representations=[repr(v)for v in raw['imaginary_values']],
                native_IsDataComplex=raw['native_IsDataComplex'],
                imaginary_values_native=raw['imaginary_values_native']))
        else:
            raw = lf.expression_values(data, expression, root / (expression.replace('.', '-')+'-raw.json'))
        axis_record=dict(actual_primary_sweep=repr(primary),primary_unit=repr(units.get(expected_primary)),
            returned_axis=[repr(v)for v in raw['pass_values']],expected_primary=expected_primary,
            expected_frequency=frequency)
        write(root/(expression.replace('.', '-')+'-primary-axis.json'),axis_record)
        checkpoint.require(type(primary)is str and primary==expected_primary and expected_primary in units,
            'Actual primary variable/unit missing or different')
        unit=units[expected_primary]
        axis=raw['pass_values']
        checkpoint.require(all(not isinstance(v,bool)for v in axis),'Boolean primary coordinates forbidden')
        if passes:
            if observation_version in(2,3) and len(axis)==12:
                checkpoint.require(callable(padding_context_provider),
                    'Independent native profile/convergence context absent for padded passes')
                raw=normalize_completed_pass_padding(raw,padding_context_provider())
                axis=raw['pass_values']
                write(root/(expression.replace('.', '-')+'-completed-passes.json'),raw['native_pass_padding'])
            checkpoint.require(type(unit)is str and unit in ('','1','dimensionless') and len(axis)==8
                and all(q.integer_equal(i+1,v)for i,v in enumerate(axis)),
                'Returned primary Pass axis must be exact dimensionless1..8')
            physical_axis=list(range(1,9))
        else:
            checkpoint.require(type(unit)is str and bool(unit) and len(axis)==1
                and q.parse_quantity('1'+unit,dimension='frequency')is not None
                and q.quantities_equal(frequency,axis[0],dimension='frequency',default_unit=unit,
                    allow_unit_conversion=True), 'Returned primary frequency coordinate/unit differs')
            parsed=q.parse_quantity(axis[0],dimension='frequency',default_unit=unit)
            checkpoint.require(parsed is not None and q.finite_numeric(parsed[0]*parsed[3]) and parsed[0]*parsed[3]>0,
                'Finite positive returned primary frequency required')
            physical_axis=[parsed[0]*parsed[3]]
        expected={'Freq':(frequency,'frequency'),**{k:(v,'power') for k,v in NOMINAL.items()}}
        if not modal:expected['Phase']=('0deg','angle')
        if observation_version in(2,3):
            checkpoint.require(set(data.intrinsics)|set(data.active_variation)==set(expected)|({'Pass'}if passes else set()),
                'Complete actual report context inventory differs')
        context = lf.observe_report_context(data, expected, root / (expression.replace('.', '-')+'-context.json'))
        if modal:
            checkpoint.require('Phase' not in data.intrinsics and 'Phase'not in data.active_variation,
                'Unexpected modal field-phase intrinsic')
            context['phase_intrinsic']=dict(status='not_applicable',report_category=category,
                native_returned=False,source_phase_proof='Independent exact GetAllSourcePhases, not an invented returnedPhase')
        context['returned_primary_axis']=dict(variable=primary,physical_values=physical_axis,
            dimension='dimensionless' if passes else 'frequency',raw=axis_record)
        checkpoint.require(len(raw['real_values']) == len(raw['imaginary_values']) == len(raw['pass_values'])
            and all(q.finite_numeric(v) for v in raw['real_values']+raw['imaginary_values']),
            'Finite complete native report values required')
        return raw, context
    finally:data.close()
def _observe_body(hfss, simir, project, root, *, proof, backend, owner_run_id=None,floor_proof=None,ledger=None):
    version=checkpoint.observation_version(simir)
    if version in(2,3):
        checkpoint.require(type(owner_run_id)is str and owner_run_id and owner_run_id!=checkpoint.ORIGINAL_RUN,
            'Actual new observation owner run ID required')
    """All raw blocks survive independent failures; no error-to-empty defaults."""
    root=Path(root);raw_hfss=hfss;hfss=ObservationApp(hfss,ledger)
    result = dict(schema='metaclaw.coax-lf-continuation-observation/3',
        project_path=str(Path(project).resolve()), accepted=False, observation_only=True,
        continuation_authorized=False, physical_qualified=False, checkpoint_usable=False,
        ordinary_solve_success=False,convergence_verified=False,blocks={})
    if version in(2,3):result['run_id']=owner_run_id
    def block(name, operation):
        try:
            value = operation(); result['blocks'][name] = dict(accepted=True, value=value)
        except BaseException as error:
            result['blocks'][name] = dict(accepted=False, error_type=type(error).__name__, message=str(error))
            if not isinstance(error,Exception):
                write(root/(name+'.json'),result['blocks'][name])
                write(root/'native-calls-cancelled.json',ledger)
                write(root/'observation-cancelled.json',result)
                raise
        write(root / (name+'.json'), result['blocks'][name])
    def paths():
        native = ReadOnlyNative(hfss.oproject, ledger)
        path = Path(str(native.GetPath())).resolve()
        checkpoint.require(path == Path(project).resolve().parent
            and native.GetName() == 'CanonicalDesign'
            and Path(hfss.results_directory).resolve() == path/'CanonicalDesign.aedtresults'
            and path != Path(proof['original_project_path']).resolve().parent, 'Loaded copied native paths differ')
        return dict(project_directory=str(path), results_directory=str(hfss.results_directory))
    block('loaded-paths', paths)
    if not result['blocks']['loaded-paths']['accepted']:
        write(root/'body-native-calls.json',ledger)
        write(root/'body-observation.json', result)
        raise ValueError('Copied native path gate refused')
    block('physics',lambda:floor.physics_floor11(hfss,simir,project,root/'physics',backend=backend,floor_proof=floor_proof,phase='saved_before_reopen'))
    block('source-definition', lambda: checkpoint.saved_source(simir, project, hfss, root))
    native = ReadOnlyNative(hfss.osolution, ledger)
    solution = checkpoint.SETUP+':LastAdaptive'
    def available():
        nominal=hfss.odesign.GetNominalVariation()
        if version==1:checkpoint.require(nominal=='','Physical nominal variation changed')
        else:nominal=validate_physical_nominal(hfss,nominal)
        names = strings(native.GetValidISolutionList(False))
        checkpoint.require(solution in [v.replace(' : ', ':') for v in names], 'LastAdaptive native solution absent')
        variations = strings(native.GetAvailableVariations(solution))
        solved = strings(native.ListVariations(solution))
        checkpoint.require('' in variations and '' in solved, 'Physical nominal solved variation absent')
        positive(native.HasFields(solution, '')); positive(native.HasMatrixData(solution, ''))
        return dict(solutions=names, available_variations=variations, solved_variations=solved,
            HasFields=1, HasMatrixData=1,nominal_variation_observation=nominal)
    block('native-solutions', available)
    expected = dict(total_tets=41821, body_tets={0:8601, 6:4158, 26:23829, 46:5233})
    def mesh():
        path = root/'native-mesh.ms'
        ReadOnlyNative(hfss.odesign, ledger).ExportMeshStats(checkpoint.SETUP, '', str(path), False)
        return observe_mesh(path, expected) if version==1 else observe_mesh_v2(path,project)
    block('current-mesh', mesh)
    block('field-database', lambda: checkpoint.field_database(project)if version==1
        else checkpoint.field_database(project,observation_version=version))
    for index, frequency in enumerate(['100MHz', '14.01GHz']):
        def matrix(frequency=frequency, index=index):
            folder = root/('matrix-'+str(index)); folder.mkdir()
            values = {}
            for expression in ['S(1,1)','S(1,2)','S(2,1)','S(2,2)']:
                raw, context = report(raw_hfss, expression, 'Modal Solution Data', solution, folder,
                    frequency=frequency,observation_version=version,ledger=ledger)
                checkpoint.require(len(raw['real_values']) == 1 and raw['native_unit'] in ('', '1'),
                    'One dimensionless native S coefficient required')
                values[expression] = dict(real=raw['real_values'], imaginary=raw['imaginary_values'], context=context)
            return values
        block('matrix-'+str(index), matrix)
    if version in(2,3):
        block('raw-profile',lambda:_profile(hfss,project,root,partial=True,run_id=owner_run_id))
    def cache():
        folder = root/'cache'; folder.mkdir()
        solution = checkpoint.SETUP+' : AdaptivePass'
        if version in(2,3):
            source=result['blocks']['source-definition']
            checkpoint.require(source['accepted'],'Independent native cache/source definition required')
            if version==3:
                checkpoint.require(result['blocks']['physics']['accepted'],
                    'Verified source physics required before native SI power query')
            binding=source['value']['cache']
            offered=lf.cache_quantities(hfss,solution,'Expression Cache',binding,folder/'offered.json')
            expression=offered[0]
            def padding_context():
                native_profile=result['blocks']['raw-profile']
                checkpoint.require(native_profile['accepted'],'Independent actual native profile refused')
                return completed_pass_padding_context(native_profile['value']['observed'],
                    (root/'native-adaptive.conv').read_text(encoding='utf-8-sig'))
            raw,context=report(raw_hfss,expression,'Modal Solution Data',solution,folder,
                frequency='100MHz',passes=True,observation_version=version,padding_context_provider=padding_context,ledger=ledger)
            checkpoint.require(all(v==0 for v in raw['imaginary_values']),'Real native cache values required')
            value=lf.explicit_loss(raw,context,si_storage_context=lf.SI_POWER_STORAGE if version==3 else None)
            value.update(source_cache=binding,native_expression=expression,convergence_qualified=False)
            if 'native_pass_padding'in raw:value['native_pass_padding']=raw['native_pass_padding']
            return value
        offered = lf.report_quantities(hfss, 'Expression Cache', solution, folder/'offered.json')
        checkpoint.require(offered.count(lf.EXPRESSION) == 1, 'Source-owned native cache unavailable')
        raw, context = report(raw_hfss, lf.EXPRESSION, 'Expression Cache', solution, folder,
            frequency='100MHz', passes=True)
        checkpoint.require(len(raw['pass_values']) == 8
            and all(q.integer_equal(i+1,v) for i,v in enumerate(raw['pass_values']))
            and all(v == 0 for v in raw['imaginary_values']), 'Exact eight completed real cache rows required')
        powers = [q.parse_quantity(str(v)+raw['native_unit'], dimension='power') for v in raw['real_values']]
        checkpoint.require(all(v is not None and v[0]*v[3] > 0 and math.isfinite(v[0]*v[3]) for v in powers),
            'Explicit positive native cache W units required')
        return dict(loss_w=[v[0]*v[3] for v in powers], context=context, convergence_qualified=False)
    block('cache-history', cache)
    def resident_common_scalar():
        checkpoint.require(result['blocks']['physics']['accepted']
            and result['blocks']['source-definition']['accepted'],
            'Verified native source expression and physics required before SI power query')
        return controlled_common_scalar(raw_hfss,project,root/'resident-common',backend=backend,run_id=owner_run_id)
    block('resident-common',resident_common_scalar)
    if version==1:block('raw-profile',lambda:_profile(hfss,project,root))
    write(root/'body-native-calls.json', ledger)
    result['accepted'] = all(v['accepted'] for v in result['blocks'].values())
    if version in(2,3):
        result['query_contract_complete']=result['accepted']
        result['unqualified_observations']=[k for k,v in result['blocks'].items()
            if v.get('accepted') and (v['value'].get('physical_unit_qualified')is False
                or k=='raw-profile')]
    write(root/'body-observation.json', result)
    return result

def observe(hfss,simir,project,root,*,proof,backend,owner_run_id,floor_proof):
    require(checkpoint.observation_version(simir)==3,'Only explicit source-bound TrueSI observation is inherited')
    root=Path(root);root.mkdir(parents=True,exist_ok=False);ledger=[]
    result=dict(accepted=False,query_contract_complete=False,physical_qualified=False,
        historical_query_numeric_provenance_requalified=False)
    try:
        with error_fence(hfss,backend,root/'whole-observation-errors')as fence:
            result=_observe_body(hfss,simir,project,root,proof=proof,backend=backend,
                owner_run_id=owner_run_id,floor_proof=floor_proof,ledger=ledger)
        result['native_error_fence']=fence
        require(result['accepted']is True,'Every new native observation block is required')
        return result
    except BaseException as error:
        result.update(accepted=False,query_contract_complete=False,
            failure=dict(type=type(error).__name__,message=str(error)))
        raise
    finally:
        write(root/'native-calls.json',ledger);write(root/'observation.json',result)

def _history(hfss, original, project, root, *, completed, before):
    """Actual SI loss; percentage-number traces retain their native semantics."""
    from .coax_lf_continuation_run import native_builtin,completed_axis,write
    from . import coax_lf_continuation as c

    solution = 'coax_full_network : AdaptivePass'; count = len(completed)
    ledger=hfss.post.ledger;proxy=hfss; cache=lf.saved_cache_binding(project,'coax_full_network')
    traces={}
    for category, prefix in [('Expression Cache','ExprCache'),('Expression Converge','ExprPctDelta'),
                              ('Expression Converge','ExprPctGoal')]:
        offered=lf.cache_quantities(proxy,solution,category,cache,root/(prefix+'-offered.json'))
        expression=prefix+'('+cache['Title']+')'
        c.require(offered.count(expression)==1,'Exact source-owned cache trace required')
        data=proxy.post.get_solution_data(expressions=expression,setup_sweep_name=solution,
            report_category='Modal Solution Data',primary_sweep_variable='Pass',
            variations={'Pass':['All'],'Freq':['100MHz'],**{k:[v] for k,v in NOMINAL.items()}})
        c.require(data is not None and data is not False, 'Actual native adaptive report absent')
        raw=native_builtin(data.get_power_expression_si(expression) if prefix=='ExprCache' else
            lf.expression_values(data,expression,root/(prefix+'-native.json')))
        write(root/(prefix+'-all-returned-slots.json'),raw)
        context=lf.observe_report_context(data,{'Freq':('100MHz','frequency'),
            **{k:(v,'power') for k,v in NOMINAL.items()}},root/(prefix+'-context.json'))
        c.require(data.primary_sweep=='Pass' and data.units_sweeps.get('Pass') in ('','1','dimensionless')
            and set(data.intrinsics)|set(data.active_variation)=={'Pass','Freq',*NOMINAL},
            'Actual dimensionless Pass and exact complete common context required')
        ids, values=completed_axis(raw,count,first_missing=prefix!='ExprCache',undefined_first=prefix=='ExprPctDelta')
        if prefix=='ExprCache':
            qualified=lf.explicit_loss(dict(raw,real_values=values),context,si_storage_context=lf.SI_POWER_STORAGE)
            values=qualified['loss_w']
        else:
            c.require(raw['native_unit']=='','Native percentage-number storage unit changed')
        traces[prefix]=dict(ids=ids,values=values,context=context,raw=raw)
    old=before['blocks']['cache-history']['value']['loss_w']
    c.require(traces['ExprCache']['values'][:8]==old,'All original SI loss cache rows must remain exact')
    goals=traces['ExprPctGoal']['values'];delta=traces['ExprPctDelta']['values']
    c.require(all(q.finite_numeric(v) and v==1 for v in goals), 'Frozen native one-percent goal changed')
    c.require(all(q.finite_numeric(v) and 0<=v<=1 for v in delta[-2:]),
        'Both genuinely new terminal native relative-loss comparisons must pass1%')
    post=hfss.osolution.GetIncludePortPostProcessing()
    c.require(type(post) in(bool,int) and post in(True,1),'Actual port postprocessing must remain enabled')
    value=dict(schema='metaclaw.coax-lf-current-mesh-expression-history/1',
        native_average_losses_w=traces['ExprCache']['values'],native_loss_pass_ids=completed,
        native_relative_delta_percent=delta,native_comparison_pass_ids=traces['ExprPctDelta']['ids'],
        final_cached_loss_w=traces['ExprCache']['values'][-1],
        two_final_native_expression_goals_satisfied=True,genuinely_new_passing_pair=completed[-2:],
        preserved_original_complete_prefix=True,storage_unit='W',SI_storage_authority=lf.SI_POWER_STORAGE,
        original_future_slots_retained=True,physical_qualified=False,
        actual_native_contexts={'loss':traces['ExprCache']['context']},
        saved_cache_binding=cache,actual_include_port_post_processing=post,cached_evaluation_context=lf.check_intrinsics(cache['Intrinsics']),report_selection_PP=NOMINAL)
    write(root/'native-calls.json',ledger);write(root/'history.json',value)
    return value

def history(hfss,original,project,root,*,completed,before,backend):
    root=Path(root);root.mkdir(parents=True,exist_ok=False);ledger=[];app=DirectApp(hfss,ledger)
    try:
        with error_fence(hfss,backend,root/'native-errors')as fence:
            try:value=_history(app,original,project,root,completed=completed,before=before)
            finally:app.post.close_data()
        value['native_error_fence']=fence
        return value
    finally:write(root/'all-native-calls.json',ledger)

def _frequency_history(hfss, original, root, *, completed):
    """All native per-frequency comparisons; undefined first is never a zero."""
    from .coax_lf_continuation_run import native_builtin,completed_axis,write
    from . import coax_lf_continuation as c

    solution=original['studies'][0]['id']+' : AdaptivePass'
    categories=list(hfss.post.available_report_types)
    c.require(len(categories)<=32 and len(set(categories))==len(categories),'Bounded actual report categories required')
    discovery=[]
    for category in categories:
        offered=lf.report_quantities(hfss,category,solution,root/('category-'+str(len(discovery))+'.json'))
        discovery.append(dict(category=category,offered_quantities=list(offered)if offered else []))
        write(root/'all-discovery.json',discovery)
    matches=[v['category']for v in discovery if v['offered_quantities'].count('Max.DeltaS')==1]
    c.require(len(matches)==1,'One actual per-frequency Max.DeltaS category required')
    rows=[]
    for index,frequency in enumerate(['100MHz','14.01GHz']):
        data=hfss.post.get_solution_data(expressions='Max.DeltaS',setup_sweep_name=solution,
            report_category=matches[0],primary_sweep_variable='Pass',variations={'Pass':['All'],'Freq':[frequency],**{k:[v]for k,v in NOMINAL.items()}})
        c.require(data is not None and data is not False,'Actual per-frequency data absent')
        raw=native_builtin(lf.expression_values(data,'Max.DeltaS',root/('f'+str(index)+'-native.json')))
        write(root/('f'+str(index)+'-all-slots.json'),raw)
        context=lf.observe_report_context(data,{'Freq':(frequency,'frequency'),**{k:(v,'power')for k,v in NOMINAL.items()}},root/('f'+str(index)+'-context.json'))
        c.require(data.primary_sweep=='Pass' and data.units_sweeps.get('Pass')in('','1','dimensionless')
            and set(data.intrinsics)|set(data.active_variation)=={'Pass','Freq',*NOMINAL} and raw['native_unit']=='',
            'Actual dimensionless Pass/DeltaS and exact native frequency context required')
        ids,values=completed_axis(raw,len(completed),first_missing=True,undefined_first=True)
        c.require(ids[-2:]==completed[-2:] and all(q.finite_numeric(v)and 0<=v<=1e-5 for v in values[-2:]),
            'Both genuinely new terminal comparisons must pass1e-5 at EACH frequency')
        rows.append(dict(frequency=frequency,passes=ids,maximum_delta_s=values,
            first_comparison_absent=ids[0]==2,first_comparison_zero_fabricated=False,
            final_two_passes_accepted=True,actual_native_context=context))
    c.require(rows[0]['passes']==rows[1]['passes'],'Both actual adaptive frequencies must have the same complete history')
    value=dict(rows=rows,accepted=True,global_curve_substituted=False,genuinely_new_pair=completed[-2:])
    write(root/'history.json',value);return value

def frequency_history(hfss,original,root,*,completed,backend):
    root=Path(root);root.mkdir(parents=True,exist_ok=False);ledger=[];app=DirectApp(hfss,ledger)
    try:
        with error_fence(hfss,backend,root/'native-errors')as fence:
            try:value=_frequency_history(app,original,root,completed=completed)
            finally:app.post.close_data()
        value['native_error_fence']=fence
        return value
    finally:write(root/'all-native-calls.json',ledger)

def common_scalar_consistency(state,reopened,reference):
    """Same six-pair scalar gate; cache selection and evaluation stay distinct."""
    from .coax_lf_expression import _codec,_quantities,validate_cache_binding,check_intrinsics
    cache=state['native_expression_cache'];cached_context=cache['actual_native_contexts']['loss']
    require(cached_context.get('native_context_verified')is True
        and type(cache.get('actual_include_port_post_processing'))in(bool,int)
        and cache['actual_include_port_post_processing']in(True,1),'Actual native cache source context required')
    binding=validate_cache_binding(cache.get('saved_cache_binding'))
    require(cache['report_selection_PP']==NOMINAL and cache['cached_evaluation_context']==check_intrinsics(binding['Intrinsics']),'Exact source-owned common cache calculation and nominal selection required')
    cc=dict(cache['cached_evaluation_context'],IncludePortPostProcessing=True)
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
