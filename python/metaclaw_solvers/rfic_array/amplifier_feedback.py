"""Replay-only, constraint-directed feedback from retained amplifier records.

This module neither selects numerical proposals nor executes a simulator. Finite
differences are observations between comparable points, not a device derivative,
gain ceiling, stability proof, or physical-model qualification.
"""
from copy import deepcopy
import json
import math
import stat
from pathlib import Path, PurePosixPath

SCHEMA = 'metahz.rfic-amplifier-feedback/1'
UNITS = {'cq_ff':'fF', 'lq_ph':'pH', 'vcc_v':'V', 'vbias_v':'V'}
METRICS = {'amplifier.transducer_gain_db':'dB', 'amplifier.s11_db':'dB',
    'amplifier.s22_db':'dB', 'amplifier.reverse_transmission_db':'dB',
    'amplifier.mu':'1', 'amplifier.mu_prime':'1', 'amplifier.k_factor':'1'}
MAX_POINTS = 4096
MAX_PAIRS = 512


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def _key(value):
    return json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':'))


def _contained(root, relative):
    if (not isinstance(relative,str) or not relative or ':' in relative or '\\' in relative
            or any(p in ('','.','..') for p in relative.split('/')) or PurePosixPath(relative).is_absolute()):
        raise ValueError('Retained deck path must be a contained relative member')
    base=Path(root).resolve();current=Path(root).absolute()
    def reject_link(path):
        info=path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',1024):
            raise ValueError('Retained deck path cannot contain a link or reparse point')
    # Check ancestors too: Python 3.11 lacks Path.is_junction on Windows.
    for ancestor in (current,*current.parents):reject_link(ancestor)
    for part in relative.split('/'):
        current=current/part
        reject_link(current)
    if not current.resolve().is_relative_to(base) or not current.is_file() or current.stat().st_size>1024**2:
        raise ValueError('Retained deck is absent, outside root or too large')
    return current


def _fixture_binding(candidate, root):
    """Exact existing source compiler, not a new description inferred from S."""
    if root is None:return {'status':'unverified','reason':'Retained deck root not supplied'}
    try:
        from . import amplifier
        from metaclaw_core import yaml_io
        from metaclaw_solvers.rfic_amplifier import study60,native_boundary
        from metaclaw_solvers.rfic_amplifier.source_model import MODEL_REVISION
        attempts=candidate['attempts']
        if len(attempts)!=1 or attempts[0]['status']!='completed':raise ValueError('One completed amplifier attempt required')
        attempt=attempts[0];request=attempt['request'];result=candidate['result']
        if (request['component']!='amplifier' or result['component']['component_id']!=request['component_id']
                or result['architecture']!=request['architecture'] or result['design_revision_id']!=request['design_revision_id']
                or result['parameters']!=request['parameters'] or candidate['parameters']!=request['parameters']
                or result['execution']['model_revision']!=MODEL_REVISION
                or result['analysis_plan']['adapter_revision']!=amplifier.REVISION
                or result['analysis_plan']['analysis']!=request['analysis']):
            raise ValueError('Request/result/model/adapter binding differs')
        parameters=amplifier._parameters(request)
        kind,frequencies=amplifier._analysis(request)
        if kind!='small_signal':raise ValueError('Only the retained small-signal fixture is supported')
        retained=yaml_io.read_yaml(_contained(root,attempt['result_path']))
        if retained!=result:raise ValueError('Retained result file differs from candidate record')
        for metric in METRICS:
            rows=[m['conditions'] for m in result['metrics'] if m.get('metric_id')==metric]
            if rows and sorted(rows,key=lambda c:c['frequency_hz'])!=amplifier.expected_metric_cases(request,metric):
                raise ValueError('Metric conditions differ from the source fixture')
        deck=_contained(root,attempt['run_path']+'/circuit.cir')
        expected=native_boundary.compile_reference_deck(study60.proposal_fixture(parameters),frequencies)
        if deck.read_text(encoding='ascii')!=expected:raise ValueError('Retained deck differs from the source compiler')
        return {'status':'exact_compiled_fixture_match','component_id':request['component_id'],
            'design_revision_id':request['design_revision_id'],'deck_reference':attempt['run_path']+'/circuit.cir',
            'fixture':'study60.proposal_fixture','adapter_revision':amplifier.REVISION,'model_revision':MODEL_REVISION,
            'cq_role':'series_input_matching_capacitor','designed_output_match_present':False,
            'output_fixture':{'C12_F':1e-6,'L8_H':1e-6},'execution_authenticated':False}
    except (ValueError,KeyError,TypeError,OSError,UnicodeError) as error:
        return {'status':'unverified','reason':str(error)}


def _point(candidate, request):
    from metaclaw_solvers.rfic_amplifier.study60 import validate_proposal
    result=candidate['result'];evidence=result.get('evidence',{})
    if (result.get('job_state')!='succeeded' or evidence.get('domain')!='device_circuit'
            or evidence.get('physical_qualified') is not False or evidence.get('model_limits_passed') is not True
            or evidence.get('model_limit_violations')!=[]):raise ValueError('Valid unqualified device-circuit result and model limits required')
    parameters=result['parameters']
    if set(parameters)!=set(UNITS) or parameters!=candidate['parameters'] or any(not _finite(v) for v in parameters.values()):
        raise ValueError('Complete finite candidate parameters required')
    validate_proposal(parameters)
    if result['component']['component_id']!=request['component_id']:raise ValueError('Component differs from campaign')
    attempts=candidate['attempts']
    if len(attempts)!=1 or attempts[0]['status']!='completed':raise ValueError('One completed attempt required')
    native=attempts[0]['request']
    if (native['component']!='amplifier' or native['component_id']!=request['component_id']
            or native['parameters']!=parameters or native['architecture']!=result['architecture']
            or native['design_revision_id']!=result['design_revision_id']
            or native['analysis']!=result['analysis_plan']['analysis']):
        raise ValueError('Candidate request/result binding differs')
    frequencies=request['frequencies_hz'];network=result['network']
    if (not frequencies or any(not _finite(f) or f<=0 for f in frequencies)
            or sorted(set(frequencies))!=frequencies or network['frequencies_hz']!=frequencies
            or network['port_order']!=['rf_in','rf_out'] or network['reference_impedance_ohm']!=[50.,50.]
            or network['wave_definition']!='rms_real_reference_power'
            or network['phasor_convention']!='exp(+j omega t), RMS, current into component'
            or network['matrix_index_order']!='S[frequency, outgoing_port, incident_port]'):
        raise ValueError('Frequency, port or wave convention differs')
    matrices=network['s']
    if len(matrices)!=len(frequencies):raise ValueError('S frequency axis differs')
    for matrix in matrices:
        if len(matrix)!=2 or any(len(row)!=2 for row in matrix):raise ValueError('Complete two-port matrix required')
        for row in matrix:
            for z in row:
                if not isinstance(z,dict) or set(z)!={'re','im'} or not all(_finite(v) for v in z.values()):
                    raise ValueError('Finite complete complex S required')
    samples={};conditions={}
    for metric,unit in METRICS.items():
        rows=[m for m in result['metrics'] if m.get('metric_id')==metric]
        if not rows:continue
        found={};contexts={}
        for row in rows:
            quantity=row.get('value',{});c=row.get('conditions',{});f=c.get('frequency_hz')
            if (row.get('validity')!='valid' or row.get('evidence_domain')!='device_circuit'
                    or quantity.get('unit')!=unit or not _finite(quantity.get('value'))
                    or f not in frequencies or f in found or c.get('analysis')!='small_signal'
                    or not _finite(c.get('temperature_C')) or not isinstance(c.get('corner'),str)
                    or c.get('reference_impedance_ohm')!=50 or c.get('source_load')!='matched 50 ohm'):
                raise ValueError('Invalid or ambiguous metric conditions: '+metric)
            found[f]=quantity['value'];contexts[f]=c
        if set(found)!=set(frequencies):raise ValueError('Metric has incomplete frequency coverage: '+metric)
        samples[metric]=found;conditions[metric]=contexts
    for required in ('amplifier.transducer_gain_db','amplifier.mu','amplifier.mu_prime'):
        if required not in samples:raise ValueError('Missing required diagnostic metric: '+required)
    base=conditions['amplifier.transducer_gain_db']
    if any(contexts!=base for contexts in conditions.values()):raise ValueError('Metrics mix analysis conditions')
    execution=result['execution'];plan=result['analysis_plan']
    if not isinstance(execution.get('model_revision'),str) or not isinstance(plan.get('adapter_revision'),str):
        raise ValueError('Model and adapter revision required')
    signature={'component_id':request['component_id'],'architecture':result['architecture'],
        'model_revision':execution['model_revision'],'model_binding':execution.get('model_binding'),
        'adapter_revision':plan['adapter_revision'],'analysis':plan['analysis'],
        'conditions':[deepcopy(base[f]) for f in frequencies],
        'port_order':network['port_order'],'reference_impedance_ohm':network['reference_impedance_ohm'],
        'wave_definition':network['wave_definition'],'phasor_convention':network['phasor_convention'],
        'matrix_index_order':network['matrix_index_order']}
    if plan['analysis']!={'kind':'small_signal','frequencies_hz':frequencies}:raise ValueError('Analysis plan differs')
    return {'id':candidate['candidate_id'],'parameters':parameters,'samples':samples,'signature':signature}


def diagnose_campaign(report, *, artifact_root=None):
    """Return deterministic feedback; no mutation, solver, model call or proposal."""
    request=report['request'];candidates=report['candidates']
    if report.get('component_kind')!='amplifier' or len(candidates)>MAX_POINTS:
        raise ValueError('Bounded amplifier campaign required')
    output={'schema':SCHEMA,'campaign_id':request['campaign_id'],'component_id':request['component_id'],
        'status':'no_admissible_points','constraint_source':deepcopy(request['constraints']),
        'candidate_diagnostics':[],'sensitivities':[],'excluded_pairs':[],'findings':[],
        'native_launches':0,'model_calls':0,'physical_qualified':False,'rf_qualified':False,
        'scope':'Retained device-circuit records; declared-condition consistency and secants only',
        'limitations':['Finite differences are secants, not local derivatives or causal physical sensitivities.',
            'A failed unconditional criterion is not observed oscillation; no passive matching gain ceiling is inferred.',
            'Typical 27 C fixture evidence does not fulfill a separate frozen 25 C physical condition.',
            'No new numerical proposal, feasibility threshold, model domain or physical topology is admitted.'],
        'next_actions':[{'id':'physical_damping_or_output_match','status':'unsupported',
            'reason':'No admitted damping topology or source-bound 60 GHz rhigh/passive layout model in this adapter; preserve the frozen gain/stability requirements.'}]}
    points=[]
    for candidate in candidates:
        if candidate.get('status')!='completed':continue
        result=candidate.get('result',{});evidence=result.get('evidence',{})
        row={'candidate_id':candidate['candidate_id'],'design_revision_id':result.get('design_revision_id'),
            'parameters':deepcopy(candidate.get('parameters')),'model_limits_passed':evidence.get('model_limits_passed'),
            'model_limit_violations':deepcopy(evidence.get('model_limit_violations',[])),
            'operating_point':deepcopy(result.get('operating_point')), 'constraints':[],
            'fixture_binding':{'status':'unverified','reason':'No admissible point'},'status':'unavailable'}
        try:
            point=_point(candidate,request)
            for spec in request['constraints']:
                values=point['samples'].get(spec['metric_id'])
                if values is None:
                    row['constraints'].append(dict(spec,status='not_evaluated',reason='Metric outside diagnostic frequency scope'));continue
                if spec['unit']!=METRICS[spec['metric_id']] or spec['comparator'] not in ('ge','le') or not _finite(spec['target']) or not _finite(spec['scale']) or spec['scale']<=0:
                    raise ValueError('Invalid frozen constraint')
                f=min(values,key=values.get) if spec['comparator']=='ge' else max(values,key=values.get)
                observed=values[f];deficit=max(0.,spec['target']-observed if spec['comparator']=='ge' else observed-spec['target'])
                row['constraints'].append(dict(spec,status='fail' if deficit else 'pass',observed=observed,
                    limiting_frequency_hz=f,deficit=deficit,normalized_violation=deficit/spec['scale']))
            row['status']='available';row['fixture_binding']=_fixture_binding(candidate,artifact_root);points.append(point)
        except (ValueError,KeyError,TypeError,OverflowError) as error:row['reason']=str(error)
        output['candidate_diagnostics'].append(row)
    output['status']='available' if points else 'no_admissible_points'
    signatures={_key(p['signature']) for p in points}
    if len(signatures)>1:output['findings'].append({'code':'MIXED_CONDITIONS','detail':'Separate model/analysis condition groups; no cross-group sensitivities'})
    seen_pairs=set()
    for parameter,unit in UNITS.items():
        groups={}
        for point in points:
            key=_key([point['signature'],{k:v for k,v in point['parameters'].items() if k!=parameter}])
            groups.setdefault(key,[]).append(point)
        for group in groups.values():
            ordered=sorted(group,key=lambda p:p['parameters'][parameter]);distinct=[]
            for point in ordered:
                if distinct and point['parameters'][parameter]==distinct[-1]['parameters'][parameter]:
                    pair=tuple(sorted([point['id'],distinct[-1]['id']]))
                    if pair not in seen_pairs:output['excluded_pairs'].append({'candidate_ids':list(pair),'reason':'Repeated parameter point; no finite difference'});seen_pairs.add(pair)
                else:distinct.append(point)
            for left,right in zip(distinct,distinct[1:]):
                if len(output['sensitivities'])>=MAX_PAIRS:break
                dx=right['parameters'][parameter]-left['parameters'][parameter]
                delta=[]
                for metric in left['samples'].keys()&right['samples'].keys():
                    for f,a in left['samples'][metric].items():
                        b=right['samples'][metric][f];slope=(b-a)/dx
                        if not _finite(slope):continue
                        delta.append({'metric_id':metric,'frequency_hz':f,'from_value':a,'to_value':b,
                            'delta':b-a,'secant':slope,'unit':METRICS[metric]+'/'+unit})
                output['sensitivities'].append({'candidate_ids':[left['id'],right['id']],'parameter':parameter,
                    'parameter_unit':unit,'delta_parameter':dx,'conditions':deepcopy(left['signature']),
                    'samples':sorted(delta,key=lambda x:(x['metric_id'],x['frequency_hz']))})
    output['sensitivity_pair_limit']=MAX_PAIRS
    bound={r['candidate_id'] for r in output['candidate_diagnostics'] if r['fixture_binding']['status']=='exact_compiled_fixture_match'}
    if bound:output['findings'].append({'code':'NO_DESIGNED_OUTPUT_MATCH','candidate_ids':sorted(bound),
        'detail':'Exact retained source fixture has input CQ/LQ matching and fixed C12/L8 output bias-tee fixtures; no designed output matching network.'})
    cq=[p for p in output['sensitivities'] if p['parameter']=='cq_ff' and set(p['candidate_ids'])<=bound]
    nonimproving=[]
    for pair in cq:
        samples=[s for s in pair['samples'] if s['metric_id']=='amplifier.mu']
        if samples and min(s['to_value'] for s in samples)<=min(s['from_value'] for s in samples):
            nonimproving.append(pair)
    # No arbitrary near-zero threshold: require actual non-improvement of the
    # worst mu, still below its frozen lower bound, across every recorded CQ step.
    mu=next((s for s in request['constraints'] if s['metric_id']=='amplifier.mu' and s['comparator']=='ge'),None)
    if mu and cq and len(nonimproving)==len(cq):
        affected_ids={identity for pair in cq for identity in pair['candidate_ids']}
        affected=[r for r in output['candidate_diagnostics'] if r['candidate_id'] in affected_ids]
        if all(any(c.get('metric_id')=='amplifier.mu' and c.get('status')=='fail' for c in r['constraints']) for r in affected):
            output['findings'].append({'code':'CQ_DID_NOT_REPAIR_LIMITING_MU','candidate_ids':sorted(affected_ids),
                'detail':'Increasing source-bound input CQ did not improve worst sampled mu and these retained points still fail its frozen threshold; this sweep does not repair that stability deficit.'})
    return output
