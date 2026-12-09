"""Bounded 60 GHz VBIC power characterization of the existing lumped fixture.

No physical matching, stability, harmonic model accuracy or fabrication claim.
Uses the shared native boundary and caller-owned campaign; import launches nothing.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import numpy as np

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier import native_boundary, study60
from metaclaw_solvers.rfic_amplifier.circuit import parse_raw, _check_cancel
from metaclaw_solvers.rfic_amplifier.circuit_t1 import operating_point, verify_consumed_models
from metaclaw_solvers.rfic_amplifier.validation import model_limits, available_source_peak_V, waves
from . import records, technology

FAMILY='array_amplifier_nonlinear'
REVISION='rfic-array-nonlinear-20261002-v2'
TIMEOUT_SECONDS=120
HARMONICS=5
WINDOW_CYCLES=64
# Opt-in policies: historical requests retain the shared boundary verbatim.
# Iteration isolation changes no residual test. The paired transient policies
# require an independent tolerance comparison, then a separate time-step study.
NUMERICAL_POLICIES={
    'legacy_strict':None,
    'strict_iterations_v1':'.options reltol=1e-9 abstol=1e-15 vntol=1e-12 itl1=200 itl4=150 method=trap maxord=2 trtol=7',
    'transient_reference_v1':'.options reltol=1e-6 abstol=1e-12 vntol=1e-9 itl1=200 itl4=150 method=trap maxord=2 trtol=7',
    'transient_refined_v1':'.options reltol=1e-7 abstol=1e-13 vntol=1e-10 itl1=200 itl4=150 method=trap maxord=2 trtol=7',
}
LIMITATIONS=[
    'Unchanged typical npn13G2 Nx=10 at 27 C; no process/temperature corner campaign',
    'Matching, bias feed, DC block, substrate and emitter returns are numerical lumped fixtures',
    'No extracted matching, physical routing, coupled array load, thermal assembly or fabrication evidence',
    'The retained model declares no authoritative frequency validity; measured coverage is not accuracy qualification at any harmonic',
    'Periodicity and time-step convergence are not large-signal stability or measurement validation',
    'Power points restart from the DC solution; ascending drive screening is not state-continuation',
]


def settings(request):
    records.validate_request(request,'amplifier')
    study60.validate_proposal(request['parameters'])
    a=request['analysis']
    required={'kind','frequencies_hz','available_powers_dbm','load_gamma','cycles','steps_per_cycle'}
    if not isinstance(a,dict) or not required<=set(a) or set(a)-required-{'startup_cycles','numerical_policy','purpose','budget_mode'} or a['kind']!='nonlinear_power':
        raise ValueError('Nonlinear analysis requires '+', '.join(sorted(required))+'; optional startup_cycles/numerical_policy/purpose only')
    f=records.frequencies(a['frequencies_hz'],maximum=1)[0]
    if f!=60e9:raise ValueError('This transient fixture is bound to nominal 60 GHz')
    powers=a['available_powers_dbm']
    purpose=a.get('purpose')
    budget_mode=a.get('budget_mode')
    if 'budget_mode' in a and budget_mode!='stop_at_aggregate_limit':raise ValueError('Unknown budget_mode')
    if 'purpose' in a and purpose!='numerical_qualification':raise ValueError('Unknown nonlinear analysis purpose')
    if purpose=='numerical_qualification':
        if powers!=[-50] or a.get('numerical_policy') not in ('transient_reference_v1','transient_refined_v1'):
            raise ValueError('Numerical qualification requires only -50 dBm and an explicit paired policy')
    elif not isinstance(powers,list) or not 2<=len(powers)<=16:raise ValueError('Require 2..16 bounded drive powers')
    powers=[records.number(p,'available power dBm',low=-50,high=-10) for p in powers]
    if powers[0]!=-50 or any(not 0<b-a<=3 for a,b in zip(powers,powers[1:])):
        raise ValueError('Start at -50 dBm; strictly increasing drive steps may not exceed 3 dB')
    gamma=a['load_gamma']
    if not isinstance(gamma,dict) or set(gamma)!={'re','im'}:raise ValueError('Closed load gamma {re,im} required')
    g=complex(records.number(gamma['re'],'gamma real'),records.number(gamma['im'],'gamma imag'))
    if abs(g)>.8:raise ValueError('Passive load exploration is capped at |gamma| <= 0.8')
    for name,allowed in [('cycles',(512,1024)),('steps_per_cycle',(64,128))]:
        if type(a[name]) is not int or a[name] not in allowed:raise ValueError(f'{name} must be one of {allowed}')
    startup=a.get('startup_cycles',0)
    if type(startup) is not int or startup not in (0,8,16):raise ValueError('startup_cycles must be 0,8 or16')
    policy=a.get('numerical_policy','legacy_strict')
    if not isinstance(policy,str) or policy not in NUMERICAL_POLICIES:raise ValueError('Unknown numerical_policy')
    return {'frequency_hz':f,'powers_dbm':powers,'load_impedance_ohm':50*(1+g)/(1-g),
            'cycles':a['cycles'],'steps_per_cycle':a['steps_per_cycle'],'startup_cycles':startup,'numerical_policy':policy,'purpose':purpose,'budget_mode':budget_mode}


def analysis_plan(request,*,ledger_allocation=None):
    s=settings(request);count=1+len(s['powers_dbm']);blockers=[]
    if not isinstance(ledger_allocation,dict) or ledger_allocation.get('families',{}).get(FAMILY,0)<count:
        blockers.append(records.blocker('FRESH_BUDGET_REQUIRED',f'{count} native launches required in {FAMILY}',
            repair_action='Allocate this prospective family and review the complete power/load plan',
            affected_scope='native nonlinear execution',owner='root'))
    elif (ledger_allocation.get('per_job_seconds',0)<TIMEOUT_SECONDS or
          ledger_allocation.get('total_seconds',0)<(TIMEOUT_SECONDS if s['budget_mode'] else count*TIMEOUT_SECONDS)):
        blockers.append(records.blocker('BUDGET_RESERVATION_TOO_SMALL','Plan exceeds declared operation/aggregate time ceiling',
            repair_action='Use a prospective allocation covering the complete capped plan',affected_scope='native execution',owner='root'))
    return {'schema':records.PLAN_SCHEMA,'component':'amplifier','adapter_revision':REVISION,
        'architecture':request['architecture'],'design_revision_id':request['design_revision_id'],
        'analysis':deepcopy(request['analysis']), 'operations':[
            {'id':'bias_and_loaded_ac','native_launches':1,'outputs':['op.raw','loaded_ac.raw'],
             'acceptance':'Stop before transient if DC model limits fail'},
            {'id':'bounded_power_sweep','native_launches':len(s['powers_dbm']),
             'acceptance':'Record each point; stop after stress, periodicity or low-drive mismatch failure'},
        ],'resource_estimate':{'native_launches':count,'dc_points':count,'source_rhs':1,
            'family':FAMILY,'timeout_seconds_per_launch':TIMEOUT_SECONDS,
            'maximum_reserved_seconds':min(count*TIMEOUT_SECONDS,ledger_allocation['total_seconds']) if s['budget_mode'] and isinstance(ledger_allocation,dict) else count*TIMEOUT_SECONDS,'threads':2,'gpu':False,
            'memory_ceiling_from_campaign':True,'failed_attempts_charged':True,
            'time_step_s':1/(s['frequency_hz']*s['steps_per_cycle']),
            'transient_stop_s':s['cycles']/s['frequency_hz'],
            'observed_native_cost':None},
        'evidence_domain':'device_circuit','physical_qualified':False,
        'qualification_readiness':'BLOCKED_DEPENDENCY','model_domain':model_domain(s['frequency_hz']),
        'admission':'blocked' if blockers else 'admitted_exploratory','blockers':blockers,
        'limitations':list(LIMITATIONS)}


def model_domain(fundamental_hz):
    """The compiled fixture fixes the original typical HBT at 27 C."""
    return technology.model_domain_readiness('rf_gain_device',fundamental_hz=fundamental_hz,
        harmonic_orders=list(range(1,HARMONICS+1)),corner='hbt_typ',temperature_c=27.)


def compile_deck(request,*,power_dbm=None):
    s=settings(request);fixture=study60.proposal_fixture(request['parameters']);f=s['frequency_hz']
    if power_dbm is not None and power_dbm not in s['powers_dbm']:raise ValueError('Drive not in frozen sweep')
    z=s['load_impedance_ohm'];amplitude=0 if power_dbm is None else available_source_peak_V(power_dbm)
    lines=[native_boundary._common()]
    options=NUMERICAL_POLICIES[s['numerical_policy']]
    if options is not None:
        header=lines[0].splitlines(keepends=True)
        if sum(line.startswith('.options ') for line in header)!=1:raise ValueError('Ambiguous native options header')
        lines[0]=''.join(options+'\n' if line.startswith('.options ') else line for line in header)
    lines += [f'{p["id"]} {p["p"]} {p["n"]} {p["value"]:.17g}' for p in fixture['elements']]
    lines += [f'VCC_SOURCE VCC 0 {fixture["supplies"]["VCC"]:.17g}',
              f'VBIAS_SOURCE VBIAS 0 {fixture["supplies"]["VBIAS"]:.17g}',
              'VT0 COLLECTOR_FEED COLLECTOR 0','VT1 BASE_FEED BASE 0',
              'XQ COLLECTOR BASE EMITTER SUBSTRATE npn13G2 Nx=10',
              'RPORT1 EXC1 INPUT_FEED 50','VIP INPUT_FEED RF_IN 0',
              'VOP OUTPUT_FEED RF_OUT 0',
              f'VP0 EXC1 0 DC 0 AC 1 SIN(0 {amplitude:.17g} {f:.17g})']
    if power_dbm is not None and s['startup_cycles']:
        duration=s['startup_cycles']/f
        envelope=f'(time < {duration:.17g} ? (1-cos({math.pi/duration:.17g}*time))/2 : 1)'
        lines[-1]=f'BEXC EXC1 0 V = {{{amplitude:.17g}*sin({2*math.pi*f:.17g}*time)*{envelope}}}'
    node='LOAD_REACTIVE' if abs(z.imag)>1e-12 else '0'
    lines.append(f'RLOAD OUTPUT_FEED {node} {z.real:.17g}')
    if z.imag>1e-12:lines.append(f'LLOAD LOAD_REACTIVE 0 {z.imag/(2*math.pi*f):.17g}')
    elif z.imag< -1e-12:lines.append(f'CLOAD LOAD_REACTIVE 0 {-1/(2*math.pi*f*z.imag):.17g}')
    lines += ['.control','set filetype=ascii','set numdgt=17','op','write op.raw all']
    if power_dbm is None:
        lines += [f'ac lin 1 {f:.17g} {f:.17g}','write loaded_ac.raw all']
    else:
        step=1/(f*s['steps_per_cycle']);stop=s['cycles']/f
        lines += [f'tran {step:.17g} {stop:.17g} 0 {step:.17g}',
            'write tran.raw v(rf_in) v(rf_out) i(vip) i(vop) v(base) v(collector) v(emitter) v(substrate) v(xq.t) i(vt0) i(vt1) i(vcc_source) i(vbias_source)']
    return '\n'.join(lines+['quit','.endc','.end',''])


def summarize_waveform(raw,request,power_dbm):
    """Uniform resampling + coherent RMS DFT, with native step adequacy gate."""
    s=settings(request);f=s['frequency_hz'];time=np.asarray(raw['time']).real
    if len(time)<100 or not np.all(np.isfinite(time)) or np.any(np.diff(time)<=0):raise ValueError('Unordered/nonfinite transient')
    required=['v(rf_in)','i(vip)','v(rf_out)','i(vop)','v(base)','v(collector)','v(emitter)',
              'v(xq.t)','i(vt0)','i(vcc_source)','i(vbias_source)']
    for name in required:
        value=np.asarray(raw[name])
        if value.shape!=time.shape or not np.all(np.isfinite(value)) or np.any(value.imag!=0):raise ValueError('Invalid real transient '+name)
    end=float(time[-1]);step=1/(f*s['steps_per_cycle'])
    if end<s['cycles']/f-step or time[0]>end-WINDOW_CYCLES/f:raise ValueError('Incomplete Fourier window/stop time')
    window=time>=end-WINDOW_CYCLES/f-step
    if np.max(np.diff(time[window]))>step*1.01:raise ValueError('Native maximum step too large for requested sampling')
    count=WINDOW_CYCLES*256;grid=end-WINDOW_CYCLES/f+np.arange(count)/(256*f)
    values={name:np.interp(grid,time,np.asarray(raw[name]).real) for name in required}
    rotation=np.exp(-2j*np.pi*f*grid)
    def phasor(name,h=1,sl=slice(None)):return math.sqrt(2)*np.mean(values[name][sl]*rotation[sl]**h)
    vin,iin,vout,iout=[phasor(n) for n in required[:4]]
    pin=float((vin*iin.conjugate()).real);pout=float(-(vout*iout.conjugate()).real)
    a,b=waves(np.array([vin,vout]),np.array([iin,iout]))
    powers=np.abs(a)**2-np.abs(b)**2
    if not np.allclose(powers,[pin,-pout],rtol=1e-10,atol=1e-15):raise ValueError('Port wave power sign mismatch')
    supplies=study60.proposal_fixture(request['parameters'])['supplies']
    dc={k:float(-voltage*np.mean(values[f'i({k.lower()}_source)'])) for k,voltage in supplies.items()};pdc=sum(dc.values())
    vbe=np.asarray(raw['v(base)']).real-np.asarray(raw['v(emitter)']).real
    vce=np.asarray(raw['v(collector)']).real-np.asarray(raw['v(emitter)']).real
    ic=np.asarray(raw['i(vt0)']).real;temperature=27+np.asarray(raw['v(xq.t)']).real
    violations=sorted(set(model_limits(vbe.min(),vce.min(),ic.min())+model_limits(vbe.max(),vce.max(),ic.max())))
    if temperature.min()< -40 or temperature.max()>125:violations.append('Junction temperature outside -40..125 C')
    settling={}
    for name in required[:4]:
        first=phasor(name,sl=slice(0,count//2));last=phasor(name,sl=slice(count//2,None))
        settling[name]=float(abs(first-last)/max(abs(last),1e-12))
    for name in ('i(vcc_source)','i(vbias_source)','v(xq.t)'):
        first=np.mean(values[name][:count//2]);last=np.mean(values[name][count//2:])
        settling[name]=float(abs(first-last)/max(abs(last),1e-9))
    settled=max(settling.values())<.01
    valid=not violations and settled and pdc>0 and pout>0 and pin>0
    available=1e-3*10**(power_dbm/10)
    harmonics=[];domain=model_domain(f);measured=domain['measured_coverage_hz']
    for order in range(1,HARMONICS+1):
        vi,ii,vo,io=[phasor(n,order) for n in required[:4]]
        harmonics.append({'order':order,'frequency_hz':order*f,'net_input_w':float((vi*ii.conjugate()).real),
                         'delivered_output_w':float(-(vo*io.conjugate()).real),
                         'frequency_within_retained_measured_coverage':bool(measured and measured[0]<=order*f<=measured[1]),
                         'model_domain_readiness':domain['frequency_cases'][order-1]['readiness'],
                         'model_domain_reason_code':domain['frequency_cases'][order-1]['reason_code']})
    total_in=float(np.mean(values['v(rf_in)']*values['i(vip)']))
    total_out=float(-np.mean(values['v(rf_out)']*values['i(vop)']))
    return records.transport({'available_source_power_dbm':power_dbm,'available_source_power_w':available,
        'net_input_fundamental_w':pin,'output_fundamental_w':pout,'dc_supply_powers_w':dc,'dc_power_w':pdc,
        'transducer_gain_db':10*math.log10(pout/available) if pout>0 else None,
        'fundamental_pae':(pout-pin)/pdc if valid else None,
        'fundamental_efficiency':pout/pdc if valid else None,
        'transfer_phase_rad':float(np.angle(vout/vin)) if abs(vin)>1e-12 else None,
        'voltage_rms_v':[vin,vout],'current_into_rms_a':[iin,iout],
        'incident_waves':[a[0],a[1]],'outgoing_waves':[b[0],b[1]],
        'harmonics':harmonics,'net_input_all_sampled_rf_w':total_in,'output_all_sampled_rf_w':total_out,
        'circuit_heat_balance_w':pdc+total_in-total_out,
        'heat_scope':'Entire numerical fixture loss, not transistor heat or spatial thermal loading',
        'device_extrema':{'vbe_v':[float(vbe.min()),float(vbe.max())],'vce_v':[float(vce.min()),float(vce.max())],
            'collector_current_a':[float(ic.min()),float(ic.max())],
            'junction_temperature_c':[float(temperature.min()),float(temperature.max())]},
        'model_limit_violations':violations,'settling_relative_change':settling,'settling_passed':settled,
        'performance_valid':bool(valid),'time_step_convergence_checked':False,
        'physical_qualified':False,'model_domain':domain,'qualification_readiness':'BLOCKED_DEPENDENCY',
        'phasor_convention':records.PHASOR_CONVENTION})


def compression(points):
    """Interpolate only a valid bracket after two consistent low-drive samples."""
    unavailable={'input_p1db_dbm':None,'status':'not_evaluated','reason':'LOW_POWER_REFERENCE_UNRESOLVED'}
    if len(points)<2 or not all(p['performance_valid'] for p in points):return unavailable
    gains=[p['transducer_gain_db'] for p in points]
    if any(g is None for g in gains) or abs(gains[0]-gains[1])>.1:return unavailable
    baseline=sum(gains[:2])/2;result={'low_power_gain_db':baseline,'input_p1db_dbm':None,
        'status':'not_reached','reason':'NO_RESOLVED_CROSSING','bracket_dbm':None,'local_refinement_required':True}
    for prior,point,ga,gb in zip(points,points[1:],gains,gains[1:]):
        if ga>baseline-1>=gb:
            pa,pb=prior['available_source_power_dbm'],point['available_source_power_dbm']
            result.update(input_p1db_dbm=pa+(pb-pa)*(ga-baseline+1)/(ga-gb),
                status='interpolated_needs_refinement',reason=None,bracket_dbm=[pa,pb]);break
    return result


def compare_resolution(coarse,fine):
    """Compare completed native results; never grant convergence from one run."""
    a=deepcopy(coarse['analysis_plan']['analysis']);b=deepcopy(fine['analysis_plan']['analysis'])
    if b.pop('steps_per_cycle')!=2*a.pop('steps_per_cycle') or b.pop('cycles')!=2*a.pop('cycles'):
        raise ValueError('Refinement requires twice the sampling and twice the transient duration')
    if a!=b:raise ValueError('Resolution comparison mixes source/load conditions')
    errors,maximum=_comparison_errors(coarse,fine)
    return {'schema':'metahz.rfic-array-nonlinear-resolution/1','relative_tolerance':.01,
        'maximum_relative_difference':maximum,'points':errors,'passed':maximum<=.01,
        'scope':'Time-step and duration sensitivity at sampled drives/loads; not RF model, stability or physical validation'}


def compare_numerical_policy(reference,refined):
    """Isolate tenfold tighter residual tolerances with unchanged time sampling."""
    a=deepcopy(reference['analysis_plan']['analysis']);b=deepcopy(refined['analysis_plan']['analysis'])
    if (a.pop('numerical_policy',None),b.pop('numerical_policy',None))!=('transient_reference_v1','transient_refined_v1'):
        raise ValueError('Require declared reference/refined numerical policy pair')
    if a!=b:raise ValueError('Tolerance comparison requires identical source/load and time sampling')
    for result in (reference,refined):
        points=result['nonlinear']['points']
        if not points:raise ValueError('Complete low-drive AC agreement required')
        error=points[0].get('low_drive_ac_relative_complex_error',math.inf)
        if not math.isfinite(error) or not 0<=error<=.02:raise ValueError('Complete low-drive AC agreement required')
        if any(not p.get('settling_passed') or p.get('model_limit_violations')!=[] for p in points):
            raise ValueError('Settling and device stress checks required')
    errors,maximum=_comparison_errors(reference,refined)
    return {'schema':'metahz.rfic-array-nonlinear-numerical-policy/1','relative_tolerance':.01,
        'maximum_relative_difference':maximum,'points':errors,'passed':maximum<=.01,
        'time_step_convergence_checked':False,'physical_qualified':False,
        'scope':'Residual-tolerance sensitivity only; separate time-step/duration refinement remains required'}


def _comparison_errors(coarse,fine):
    for key in ('architecture','design_revision_id','parameters'):
        if coarse[key]!=fine[key]:raise ValueError('Resolution comparison mixes design inputs')
    if coarse['component']['component_id']!=fine['component']['component_id']:
        raise ValueError('Resolution comparison mixes component instances')
    x,y=coarse['nonlinear'],fine['nonlinear']
    if x['stop_reason'] or y['stop_reason'] or len(x['points'])!=len(y['points']):
        raise ValueError('Complete equivalent native sweeps required')
    for result in (coarse,fine):
        expected=result['analysis_plan']['analysis']['available_powers_dbm']
        if [p['available_source_power_dbm'] for p in result['nonlinear']['points']]!=expected:
            raise ValueError('Complete ordered frozen power sweep required')
    errors=[]
    for left,right in zip(x['points'],y['points']):
        if not left['performance_valid'] or not right['performance_valid']:raise ValueError('Invalid point cannot establish convergence')
        if left['available_source_power_dbm']!=right['available_source_power_dbm']:raise ValueError('Power point mismatch')
        row={'available_source_power_dbm':left['available_source_power_dbm']}
        for key in ('output_fundamental_w','net_input_fundamental_w','dc_power_w'):
            row[key]=abs(left[key]-right[key])/max(abs(right[key]),1e-15)
        lc,rc=left['voltage_rms_v'][1],right['voltage_rms_v'][1]
        lv,rv=complex(lc['re'],lc['im']),complex(rc['re'],rc['im'])
        row['complex_output_voltage']=abs(lv-rv)/max(abs(rv),1e-12)
        if not all(math.isfinite(v) for v in row.values()):raise ValueError('Nonfinite comparison')
        errors.append(row)
    maximum=max((v for row in errors for key,v in row.items() if key!='available_source_power_dbm'),default=math.inf)
    if not math.isfinite(maximum):raise ValueError('No finite convergence comparison')
    return errors,maximum


def qualification_requests(request):
    """Three explicit conditions separate residual from sampling sensitivity."""
    s=settings(request)
    if (s['purpose'],s['numerical_policy'],s['cycles'],s['steps_per_cycle'],s['startup_cycles'])!=(
            'numerical_qualification','transient_reference_v1',512,64,8):
        raise ValueError('Qualification seed requires reference policy, 512/64 and eight startup cycles')
    conditions=[]
    for identity,policy,cycles,steps in [('reference','transient_reference_v1',512,64),
            ('tolerance_refined','transient_refined_v1',512,64),('sampling_refined','transient_refined_v1',1024,128)]:
        value=deepcopy(request);value['analysis'].update(numerical_policy=policy,cycles=cycles,steps_per_cycle=steps)
        settings(value);conditions.append({'id':identity,'request':value,'maximum_native_launches':2})
    return conditions


def evaluate_qualification(request,run_dir,*,ledger,cancel_check=None):
    """One-shot charged diagnostic sequence; fail closed and never auto-retry.

    Caller supplies the admitted shared ledger and absolute-deadline callback.
    Each underlying native boundary checks cancellation and the campaign budget.
    Completed stages remain replayable through the existing single-run adapter.
    """
    conditions=qualification_requests(request);root=Path(run_dir)
    allocation=getattr(ledger,'allocation',None)
    if not isinstance(allocation,dict) or allocation.get('families',{}).get(FAMILY,0)<6:
        raise ValueError('Qualification sequence requires prospective six-operation allocation')
    root.mkdir(parents=True,exist_ok=False)
    state={'schema':'metahz.rfic-numerical-qualification-campaign/1','conditions':[c['id'] for c in conditions],
        'completed_conditions':[],'status':'running','comparisons':{},'physical_qualified':False,
        'optimizer_metrics_promoted':False,'automatic_retries':0}
    yaml_io.write_yaml(root/'conditions.yaml',conditions);results=[]
    try:
        for condition in conditions:
            _check_cancel(cancel_check)
            result=evaluate(condition['request'],root/condition['id'],ledger=ledger,cancel_check=cancel_check)
            results.append(result);state['completed_conditions'].append(condition['id'])
            if result['nonlinear']['stop_reason'] or any(not p['performance_valid'] for p in result['nonlinear']['points']):
                state.update(status='failed',reason='INVALID_NUMERICAL_POINT');break
            if len(results)==2:
                comparison=compare_numerical_policy(*results);state['comparisons']['residual_tolerances']=comparison
                if not comparison['passed']:
                    state.update(status='failed',reason='RESIDUAL_TOLERANCE_SENSITIVITY');break
            if len(results)==3:
                comparison=compare_resolution(results[1],results[2]);state['comparisons']['sampling_and_duration']=comparison
                state.update(status='sampled_numerical_checks_passed' if comparison['passed'] else 'failed',
                             reason=None if comparison['passed'] else 'SAMPLING_DURATION_SENSITIVITY')
    except BaseException as exc:
        state.update(status='failed_or_interrupted',exception_type=type(exc).__name__,reason=str(exc))
        raise
    finally:
        yaml_io.write_yaml(root/'qualification-summary.yaml',state)
    return state


def _read_stage(root,request,power=None):
    root=Path(root)
    if (root/'circuit.cir').read_text(encoding='ascii')!=compile_deck(request,power_dbm=power):
        raise ValueError('Retained nonlinear deck differs from frozen request')
    if not (root/'native-receipt.yaml').is_file():raise ValueError('Completed native receipt required')
    return parse_raw(root/('loaded_ac.raw' if power is None else 'tran.raw'))


def _point(raw,request,power,ac,*,first):
    point=summarize_waveform(raw,request,power)
    if first:
        expected=ac['v(rf_out)'][0]*(-1j*available_source_peak_V(power)/math.sqrt(2))
        actual=complex(point['voltage_rms_v'][1]['re'],point['voltage_rms_v'][1]['im'])
        error=float(abs(actual-expected)/max(abs(expected),1e-12))
        point['low_drive_ac_relative_complex_error']=error
        if error>.02:
            point['performance_valid']=False
            point['invalid_reason']='LOW_DRIVE_AC_MISMATCH'
    return point


def evaluate(request,run_dir,*,ledger,cancel_check=None,model_snapshot=None,resume=False):
    """Sequential charged stages; every completed point survives a later failure."""
    plan=analysis_plan(request,ledger_allocation=getattr(ledger,'allocation',None))
    if plan['blockers']:raise records.Blocked(plan['blockers'])
    root=Path(run_dir)
    if resume:
        if yaml_io.read_yaml(root/'request.yaml')!=request:raise ValueError('Resume request differs from frozen input')
        if yaml_io.read_yaml(root/'plan.yaml')!=plan:raise ValueError('Resume plan differs from frozen plan')
    else:
        root.mkdir(parents=True,exist_ok=False)
        yaml_io.write_yaml(root/'request.yaml',request);yaml_io.write_yaml(root/'plan.yaml',plan)
    s=settings(request);fixture=study60.proposal_fixture(request['parameters']);points=[]
    def run(stage,power=None):
        _check_cancel(cancel_check)
        if (root/stage).exists():
            if not resume:raise FileExistsError('Native stage already exists')
            _read_stage(root/stage,request,power)
            return None
        try:
            timeout=TIMEOUT_SECONDS
            if s['budget_mode']:
                timeout=min(timeout,math.floor(ledger.snapshot()['remaining_seconds']))
                if timeout<1:raise TimeoutError('Aggregate campaign budget exhausted; completed points retained')
            native=native_boundary.execute_native(compile_deck(request,power_dbm=power),root/stage,
                ledger=ledger,case=f'{request["design_revision_id"]}:{request["component_id"]}:{stage}',
                family=FAMILY,timeout_seconds=timeout,cancel_check=cancel_check,model_snapshot=model_snapshot,
                resources={'frequency_hz':s['frequency_hz'],'available_power_dbm':power,'cycles':s['cycles'] if power is not None else 0})
        except BaseException as exc:
            yaml_io.write_yaml(root/(stage+'-failure.yaml'),{'stage':stage,'power_dbm':power,
                'exception_type':type(exc).__name__,'message':str(exc),'native_receipt_in_campaign':True,
                'automatic_retry':False})
            raise
        if model_snapshot is not None:verify_consumed_models(root/stage,model_snapshot)
        return native
    run('bias-ac')
    dc=operating_point(parse_raw(root/'bias-ac/op.raw'),fixture)
    if dc['model_limit_violations']:
        yaml_io.write_yaml(root/'dc-rejected.yaml',dc)
        raise ValueError('DC model limits failed before power sweep')
    ac=_read_stage(root/'bias-ac',request)
    if not np.isclose(ac['frequency'][0].real,s['frequency_hz'],rtol=1e-12):raise ValueError('AC frequency mismatch')
    stop_reason=None
    for index,power in enumerate(s['powers_dbm']):
        run(f'power-{index:02d}',power)
        point=_point(_read_stage(root/f'power-{index:02d}',request,power),request,power,ac,first=index==0)
        points.append(point)
        point_file=root/f'power-{index:02d}'/'point.yaml'
        if point_file.exists():
            if yaml_io.read_yaml(point_file)!=point:raise ValueError('Retained point differs from native replay')
        else:yaml_io.write_yaml(point_file,point)
        if not point['performance_valid']:
            stop_reason=point.get('invalid_reason','MODEL_LIMIT_OR_SETTLING_FAILURE');break
    result=assemble_result(request,points,dc,stop_reason=stop_reason)
    if (root/'nonlinear-result.yaml').exists():
        if yaml_io.read_yaml(root/'nonlinear-result.yaml')!=result:raise ValueError('Retained result differs from replay')
    else:yaml_io.write_yaml(root/'nonlinear-result.yaml',result)
    return result


def replay(request,run_dir):
    """Recompute completed results without any solver discovery or launch."""
    root=Path(run_dir);s=settings(request)
    if yaml_io.read_yaml(root/'request.yaml')!=request:raise ValueError('Replay request differs from frozen input')
    ac=_read_stage(root/'bias-ac',request)
    dc=operating_point(parse_raw(root/'bias-ac/op.raw'),study60.proposal_fixture(request['parameters']))
    if dc['model_limit_violations']:raise ValueError('Retained DC is outside model limits')
    points=[];stop_reason=None
    for index,power in enumerate(s['powers_dbm']):
        point=_point(_read_stage(root/f'power-{index:02d}',request,power),request,power,ac,first=index==0)
        points.append(point)
        if not point['performance_valid']:
            stop_reason=point.get('invalid_reason','MODEL_LIMIT_OR_SETTLING_FAILURE');break
    return assemble_result(request,points,dc,stop_reason=stop_reason)


def assemble_result(request,points,dc,*,stop_reason=None):
    from . import amplifier
    s=settings(request);metrics=[];points=deepcopy(points)
    phases=[p['transfer_phase_rad'] for p in points]
    if phases and all(p is not None for p in phases):
        unwrapped=np.unwrap(phases)
        for point,phase in zip(points,unwrapped):point['am_pm_relative_to_first_rad']=float(phase-unwrapped[0])
    for point in points:
        conditions={'frequency_hz':s['frequency_hz'],'available_source_power_dbm':point['available_source_power_dbm'],
                    'load_gamma':request['analysis']['load_gamma'],'analysis':'nonlinear_power'}
        for identity,key,unit,kind in [('amplifier.output_power_w','output_fundamental_w','W','power'),
             ('amplifier.pae','fundamental_pae','1','linear_power_ratio'),
             ('amplifier.dc_power_w','dc_power_w','W','power'),
             ('amplifier.transducer_gain_db','transducer_gain_db','dB','log_power_ratio')]:
            value=point[key];valid=point['performance_valid'] and value is not None
            reason=None if valid else 'NONLINEAR_POINT_INVALID'
            if s['purpose']=='numerical_qualification':
                valid=False;reason='NUMERICAL_QUALIFICATION_PENDING'
            item=records.metric(identity,value if valid else None,unit,kind,evidence_domain='device_circuit',
                conditions=conditions,validity='valid' if valid else 'invalid',reason_code=reason)
            metrics.append(item)
    expected_cases=[{'frequency_hz':s['frequency_hz'],'available_source_power_dbm':power,
                    'load_gamma':deepcopy(request['analysis']['load_gamma']),'analysis':'nonlinear_power'}
                    for power in s['powers_dbm']]
    return records.transport({'schema':records.RESULT_SCHEMA,'job_state':'succeeded','component_kind':'amplifier',
        'architecture':request['architecture'],'design_revision_id':request['design_revision_id'],
        'component':amplifier.component(request),'parameters':deepcopy(request['parameters']),
        'analysis_plan':{'adapter_revision':REVISION,'analysis':deepcopy(request['analysis'])},
        'operating_point':dc,'metrics':metrics,
        'requirement_evaluations':[records.requirement_evaluation(r,metrics,expected_cases=expected_cases)
                                  for r in request.get('requirements',[])],
        'nonlinear':{'points':points,'compression':compression(points),'stop_reason':stop_reason,
                     'completed_power_points':len(points),'requested_power_points':len(s['powers_dbm']),
                     'load_impedance_ohm':s['load_impedance_ohm'],'harmonic_termination':'same physical series R/L or R/C numerical fixture at all frequencies',
                     'port_planes':{'input':'RF_IN to node0, before CQ','output':'RF_OUT to node0, after ideal DC block',
                                    'dc':'VCC_SOURCE and VBIAS_SOURCE, delivered power includes both supplies'},
                     'current_sign':'VIP/VOP both point into amplifier','source_reference_ohm':50.,
                     'compression_verified':False,'time_step_convergence_checked':False},
        'execution':{'native_launches':1+len(points),'family':FAMILY},
        'evidence':{'domain':'device_circuit','physical_qualified':False,'fabrication_ready':False,
                    'qualification_readiness':'BLOCKED_DEPENDENCY','model_domain':model_domain(s['frequency_hz']),
                    'scope':'Native nonlinear numerical fixture; RF accuracy unqualified','limitations':list(LIMITATIONS)}})
