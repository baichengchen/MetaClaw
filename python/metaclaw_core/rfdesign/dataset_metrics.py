"""Bounded named-axis views of existing artifacts, without a new artifact store.

Sparse samples preserve missing coverage. Requests independently freeze axes;
results use the existing MetricResult and RequirementEvaluation contracts.
"""
import cmath
import itertools
import math
from copy import deepcopy
from . import budget, units
from .records import closed, finite_number, identifier, same

VERSION = '1.0.0'
MAX_SAMPLES = 16384


def _coordinates(axes, order):
    return list(itertools.product(*(axes[name] for name in order)))


def _coverage(order, key):
    # Positional indices are deliberately excluded; IDs name actual coordinates.
    return '|'.join(f'{len(name)}:{name}={type(value).__name__}:{len(str(value))}:{value}' for name,value in zip(order,key)) or 'all'


def _number(value):
    if isinstance(value,dict):
        closed(value,'complex',('re','im'))
        return complex(finite_number(value['re'],'re'),finite_number(value['im'],'im'))
    return finite_number(value,'sample.value')


def _invalid(reason, validity='invalid'):
    return (None,validity,reason)


def evaluate_dataset_metric(request, *, dataset, expected_binding):
    """Evaluate a versioned transform followed by explicitly ordered reductions.

    Dataset view: artifact_id, binding, axis_order, axes, unit, quantity_kind,
    samples [{coordinates: {axis: coordinate}, value, validity, reason_code?}].
    Request axes are independent required coverage, never inferred from samples.
    """
    closed(dataset,'dataset',('artifact_id','binding','axis_order','axes','unit','quantity_kind','samples'))
    closed(request,'request',('version','metric_id','required_axes','operation','reductions','output_unit','output_kind'),('group_delay_policy',))
    if request['version']!=VERSION:raise ValueError('Unsupported dataset metric version')
    identifier(request['metric_id'],'metric_id')
    if not isinstance(expected_binding,dict) or not expected_binding or not same(dataset['binding'],expected_binding):raise ValueError('Dataset binding differs')
    if not isinstance(dataset['artifact_id'],str) or not dataset['artifact_id']:raise ValueError('Artifact identity required')
    order=dataset['axis_order'];axes=request['required_axes']
    if not isinstance(order,list) or not order or len(order)>8 or any(not isinstance(n,str) for n in order) or not isinstance(axes,dict) or not isinstance(dataset['axes'],dict):
        raise ValueError('Explicit unique named axes required')
    if len(set(order))!=len(order) or set(order)!=set(axes) or set(order)!=set(dataset['axes']):
        raise ValueError('Explicit unique named axes required')
    if not isinstance(dataset['samples'],list) or not isinstance(request['reductions'],list) or len(request['reductions'])>len(order):
        raise ValueError('Bounded sample and reduction lists required')
    for name in order:
        identifier(name,'axis')
        for values in (axes[name],dataset['axes'][name]):
            if not isinstance(values,list) or not values or any(type(v) not in (str,int,float) or isinstance(v,float) and not math.isfinite(v) for v in values):
                raise ValueError('Finite named axis coordinates required')
            if len(set(values))!=len(values):raise ValueError('Duplicate axis coordinates')
        if not set(dataset['axes'][name])<=set(axes[name]):raise ValueError('Observed axis exceeds requested coverage')
    count=math.prod(len(axes[n]) for n in order)
    if count>MAX_SAMPLES or len(dataset['samples'])>MAX_SAMPLES:raise ValueError('Dataset metric size limit exceeded')
    keys=_coordinates(axes,order);values={key:_invalid('MISSING_SAMPLE','unavailable') for key in keys};seen=set()
    for sample in dataset['samples']:
        closed(sample,'sample',('coordinates','value','validity'),('reason_code',))
        if not isinstance(sample['coordinates'],dict):raise ValueError('Named sample coordinate mapping required')
        if set(sample['coordinates'])!=set(order):raise ValueError('Sample coordinate axes differ')
        if any(type(v) not in (str,int,float) or isinstance(v,float) and not math.isfinite(v) for v in sample['coordinates'].values()):
            raise ValueError('Finite nonboolean sample coordinates required')
        key=tuple(sample['coordinates'][n] for n in order)
        if key in seen or key not in values:raise ValueError('Duplicate or out-of-scope sample')
        if any(sample['coordinates'][n] not in dataset['axes'][n] for n in order):raise ValueError('Undeclared observed coordinate')
        seen.add(key);validity=sample['validity']
        if validity not in budget.METRIC_VALIDITY:raise ValueError('Unknown sample validity')
        if validity=='valid':values[key]=(_number(sample['value']),'valid',None)
        else:
            if sample['value'] is not None or not sample.get('reason_code'):raise ValueError('Invalid sample requires null and reason')
            values[key]=_invalid(sample['reason_code'],validity)
    source=units.Q.of(1.,dataset['unit'],dataset['quantity_kind'])
    if units.quantity(1.,dataset['unit'],dataset['quantity_kind'])['unit']!=dataset['unit']:
        raise ValueError('Dataset values must use canonical SI units')
    target_record=units.quantity(1.,request['output_unit'],request['output_kind'])
    if target_record['unit']!=request['output_unit']:raise ValueError('Metric output unit must be canonical')
    target_dim=units.dimension_of(request['output_kind'])
    operation=request['operation']
    if operation=='group_delay':
        if source.kind!='linear_amplitude_ratio':raise ValueError('Group delay requires a declared amplitude transfer ratio')
        if 'frequency' not in order:raise ValueError('Group delay requires named frequency axis')
        expected=units.Q.of(1.,'s')
        policy=closed(request.get('group_delay_policy'),'group_delay_policy',('unwrap','stencil','magnitude_floor','max_abs_delay_s','max_phase_step_rad'))
        if policy['unwrap']!='nearest_continuous' or policy['stencil']!='quadratic_three_point':raise ValueError('Explicit reviewed differentiation policy required')
        floor=finite_number(policy['magnitude_floor'],'magnitude_floor');bound=finite_number(policy['max_abs_delay_s'],'max_abs_delay_s');limit=finite_number(policy['max_phase_step_rad'],'max_phase_step_rad')
        freq=axes['frequency']
        if len(freq)<3 or any(type(f) not in (int,float) or f<=0 for f in freq) or any(b<=a for a,b in zip(freq,freq[1:])):
            raise ValueError('At least three strictly increasing frequencies in Hz required')
        if floor<=0 or bound<=0 or not 0<limit<math.pi:raise ValueError('Positive magnitude/delay bounds and sub-pi phase ceiling required')
        if any(2*math.pi*bound*(b-a)>=limit for a,b in zip(freq,freq[1:])):raise ValueError('Frequency sampling cannot resolve declared delay bound')
        fi=order.index('frequency');out={}
        for key in keys:
            pos=freq.index(key[fi]);start=max(0,min(pos-1,len(freq)-3));support=freq[start:start+3]
            points=[values[key[:fi]+(f,)+key[fi+1:]] for f in support]
            if any(v[1]!='valid' for v in points):
                out[key]=_invalid('DERIVATIVE_SUPPORT_MISSING','unavailable' if all(v[1]=='unavailable' for v in points) else 'invalid');continue
            if any(abs(v[0])<=floor for v in points):out[key]=_invalid('TRANSFER_NEAR_ZERO');continue
            phase=[cmath.phase(points[0][0])]
            for left,right in zip(points,points[1:]):
                delta=cmath.phase(right[0]/left[0]);phase.append(phase[-1]+delta)
            if any(abs(b-a)>=limit for a,b in zip(phase,phase[1:])):out[key]=_invalid('PHASE_UNWRAP_AMBIGUOUS');continue
            x=key[fi];slope=0.
            for i in range(3):
                j,k=[n for n in range(3) if n!=i]
                slope+=phase[i]*(2*x-support[j]-support[k])/((support[i]-support[j])*(support[i]-support[k]))
            delay=-slope/(2*math.pi)
            out[key]=(delay,'valid',None) if abs(delay)<=bound else _invalid('DELAY_BOUND_EXCEEDED')
        values=out
    else:
        if 'group_delay_policy' in request:raise ValueError('Unexpected differentiation policy')
        if operation=='identity':expected=source
        elif operation=='abs2':expected=source.abs2()
        elif operation in ('amplitude_db','power_db'):
            kind='linear_amplitude_ratio' if operation=='amplitude_db' else 'linear_power_ratio'
            if source.kind!=kind:raise ValueError('Logarithm requires explicit amplitude/power ratio kind')
        else:raise ValueError('Unsupported dataset operation')
        for key,(value,validity,reason) in values.items():
            if validity!='valid':continue
            if operation=='identity':
                if isinstance(value,complex) and value.imag!=0:values[key]=_invalid('COMPLEX_SCALAR_REDUCTION');continue
                value=value.real if isinstance(value,complex) else value
            elif operation=='abs2':
                try:value=abs(value)**2
                except OverflowError:values[key]=_invalid('NONFINITE_METRIC');continue
            else:
                if operation=='power_db' and (isinstance(value,complex) or value<=0):values[key]=_invalid('NONPOSITIVE_POWER_RATIO');continue
                if abs(value)==0:values[key]=_invalid('LOG_ZERO');continue
                value=(20 if operation=='amplitude_db' else 10)*math.log10(abs(value))
            values[key]=(value,'valid',None) if math.isfinite(value) else _invalid('NONFINITE_METRIC')
    if operation in ('amplitude_db','power_db'):
        if request['output_kind']!=('log_amplitude_ratio' if operation=='amplitude_db' else 'log_power_ratio'):
            raise ValueError('Explicit amplitude/power logarithm output kind required')
    elif expected.dim!=target_dim:raise ValueError('Metric output dimension differs')
    elif operation=='identity' and source.kind!=request['output_kind']:
        raise ValueError('Identity metric must retain semantic quantity kind')
    elif operation=='abs2':
        squared_kind={'linear_amplitude_ratio':'linear_power_ratio',
                      'power_wave_amplitude':'power','length':'area'}.get(source.kind)
        if squared_kind is None or squared_kind!=request['output_kind']:
            raise ValueError('Squared metric needs an admitted semantic quantity mapping')
    current=list(order)
    for reduction in request['reductions']:
        closed(reduction,'reduction',('axis','op'));name=reduction['axis'];op=reduction['op']
        if name not in current or op not in ('min','max','mean'):raise ValueError('Explicit valid reduction axis/order required')
        index=current.index(name);groups={}
        if request['output_kind'] in ('angle','absolute_temperature') and op=='mean':
            raise ValueError('Mean requires a declared circular/affine metric policy')
        for key,value in values.items():groups.setdefault(key[:index]+key[index+1:],[]).append(value)
        values={}
        for key,group in groups.items():
            if any(x[1]!='valid' for x in group):values[key]=_invalid('REDUCTION_COVERAGE_INCOMPLETE','unavailable' if all(x[1]=='unavailable' for x in group) else 'invalid');continue
            numeric=[x[0] for x in group]
            try:value=math.fsum(x/len(numeric) for x in numeric) if op=='mean' else min(numeric) if op=='min' else max(numeric)
            except OverflowError:values[key]=_invalid('NONFINITE_METRIC');continue
            values[key]=(value,'valid',None)
        current.pop(index)
    provenance={'artifact_id':dataset['artifact_id'],'binding':deepcopy(expected_binding),'operation_version':VERSION,'sampled_coverage_only':True}
    results=[]
    for key,(value,validity,reason) in values.items():
        quantity=units.quantity(value,request['output_unit'],request['output_kind']) if validity=='valid' else None
        results.append(budget.metric_result(request['metric_id'],quantity,validity,provenance,_coverage(current,key),reason))
    return {'metrics':results,'required_coverage':[r['coverage_ref'] for r in results],'remaining_axes':current,
        'required_axes':deepcopy(axes),'output_unit':request['output_unit'],'output_kind':request['output_kind'],
        'request':deepcopy(request),'binding':deepcopy(expected_binding),'source_artifact_id':dataset['artifact_id'],
        'continuous_domain_qualified':False}


def evaluate_dataset_requirement(requirement, evaluation, *, expected_request=None, expected_binding=None):
    budget.validate_requirement(requirement)
    closed(evaluation,'evaluation',('metrics','required_coverage','remaining_axes','required_axes','output_unit','output_kind',
        'request','binding','source_artifact_id','continuous_domain_qualified'))
    request=evaluation['request']
    closed(request,'request',('version','metric_id','required_axes','operation','reductions','output_unit','output_kind'),('group_delay_policy',))
    if expected_request is not None and not same(request,expected_request):raise ValueError('Frozen metric request differs')
    if expected_binding is not None and not same(evaluation['binding'],expected_binding):raise ValueError('Frozen metric binding differs')
    if request['version']!=VERSION or not same(request['required_axes'],evaluation['required_axes']):raise ValueError('Required axes differ from captured request')
    if request['output_unit']!=evaluation['output_unit'] or request['output_kind']!=evaluation['output_kind']:raise ValueError('Output quantity differs from captured request')
    axes=evaluation['required_axes'];remaining=evaluation['remaining_axes']
    if not isinstance(axes,dict) or not isinstance(remaining,list) or len(set(remaining))!=len(remaining):raise ValueError('Explicit remaining axes required')
    reduced=[]
    for reduction in request['reductions']:
        closed(reduction,'reduction',('axis','op'))
        if reduction['axis'] not in axes or reduction['axis'] in reduced or reduction['op'] not in ('min','max','mean'):
            raise ValueError('Reduction differs from a unique requested axis')
        reduced.append(reduction['axis'])
    if set(remaining)!=set(axes)-set(reduced):raise ValueError('Remaining coverage axes differ')
    for values in axes.values():
        if not isinstance(values,list) or not values or any(type(v) not in (str,int,float) or isinstance(v,float) and not math.isfinite(v) for v in values) or len(set(values))!=len(values):
            raise ValueError('Required coordinate domain is invalid')
    if math.prod(len(v) for v in axes.values())>MAX_SAMPLES:raise ValueError('Coverage size exceeds limit')
    required=[_coverage(remaining,key) for key in _coordinates(axes,remaining)]
    if evaluation['required_coverage']!=required:raise ValueError('Returned coverage differs from frozen required axes')
    if not isinstance(evaluation['metrics'],list) or len(evaluation['metrics'])!=len(required):raise ValueError('Metric coverage is incomplete')
    if [m.get('coverage_ref') for m in evaluation['metrics']]!=required:raise ValueError('Metric coverage differs or contains duplicates')
    for metric in evaluation['metrics']:
        closed(metric,'metric',('metric_id','value','validity','provenance','coverage_ref'),('reason_code',))
        expected_provenance={'artifact_id':evaluation['source_artifact_id'],'binding':evaluation['binding'],
            'operation_version':VERSION,'sampled_coverage_only':True}
        if not same(metric['provenance'],expected_provenance):raise ValueError('Metric provenance differs')
        budget.metric_result(metric['metric_id'],metric['value'],metric['validity'],metric['provenance'],metric['coverage_ref'],metric.get('reason_code'))
        if metric['value'] is not None:
            q=units.validate_quantity(metric['value'])
            if not same(q,metric['value']):raise ValueError('Metric quantity must be canonical')
            if q['unit']!=evaluation['output_unit'] or q['quantity_kind']!=evaluation['output_kind']:raise ValueError('Metric quantity differs')
    if any(r['metric_id']!=requirement['metric'] for r in evaluation['metrics']):raise ValueError('Requirement metric binding differs')
    wanted=requirement['scope'].get('frequencies_hz')
    if wanted and set(wanted)!=set(evaluation['required_axes'].get('frequency',[])):
        raise ValueError('Requirement frequency coverage differs from frozen metric request')
    band=requirement['scope'].get('frequency_band_hz')
    if band:
        frequencies=evaluation['required_axes'].get('frequency')
        if not frequencies or any(type(f) not in (int,float) or not band[0]<=f<=band[1] for f in frequencies):
            raise ValueError('Metric frequencies extend outside requirement band or lack frequency axis')
    if any(requirement['scope'].get(key) for key in ('beam_request_ids','corner_ids','component_ids','conditions')):
        raise ValueError('Requirement scope filter needs an explicit mapped dataset adapter')
    targets=requirement['target'] if requirement['comparator']=='between' else [requirement['target']]
    for target in targets:
        if target is not None:
            q=units.validate_quantity(target)
            if q['unit']!=evaluation['output_unit'] or q['quantity_kind']!=evaluation['output_kind']:
                raise ValueError('Requirement target quantity differs from metric')
    samples=[{'coverage_id':r['coverage_ref'],'value':None if r['value'] is None else r['value']['value'],
        'validity':r['validity'],'metric_result_id':r['metric_id'],**({'reason_code':r['reason_code']} if 'reason_code' in r else {})} for r in evaluation['metrics']]
    result=budget.evaluate_requirement(requirement,samples,evaluation['required_coverage'])
    if reduced:
        # A transform's requested reduction is not automatically the physical
        # requirement's quantifier. A separate frozen metric definition is needed.
        result.update(outcome='inconclusive',reason_code='PRE_REDUCED_REQUIREMENT_UNQUALIFIED')
    if result['outcome']=='pass' and requirement['scope'].get('frequency_band_hz'):
        result.update(outcome='inconclusive',reason_code='CONTINUOUS_BAND_UNQUALIFIED')
    return result
