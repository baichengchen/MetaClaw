"""Software-only wave, stress, admission and compression boundary tests."""
from copy import deepcopy
import math
import numpy as np
import pytest
from metaclaw_solvers.rfic_array import amplifier, nonlinear


@pytest.fixture
def power_request(amplifier_request):
    r=deepcopy(amplifier_request)
    r['analysis']={'kind':'nonlinear_power','frequencies_hz':[60e9],
        'available_powers_dbm':[-50,-47],'load_gamma':{'re':0.,'im':0.},'cycles':512,'steps_per_cycle':64}
    return r


def waveform(power_request,*,stress=False,drift=False):
    f=60e9;t=np.arange(512*256+1)/(f*256);phase=2*np.pi*f*t
    vin=.001*np.sin(phase);vout=.01*np.sin(phase+.2)
    if drift:vout*=1+.2*(t/t[-1])
    return {'time':t,'v(rf_in)':vin,'i(vip)':vin/50,'v(rf_out)':vout,'i(vop)':-vout/50,
        'v(base)':.9+.001*np.sin(phase),'v(collector)':1.3+(.4 if stress else .01)*np.sin(phase),
        'v(emitter)':np.zeros_like(t),'v(xq.t)':np.ones_like(t)*4,'i(vt0)':np.ones_like(t)*.01,
        'i(vcc_source)':np.ones_like(t)*-.01,'i(vbias_source)':np.ones_like(t)*-.0001}


def test_closed_plan_accounts_every_point_and_never_drops_settings(power_request,fake_ledger):
    plan=amplifier.analysis_plan(power_request,ledger_allocation=fake_ledger({nonlinear.FAMILY:3}).allocation)
    assert plan['admission']=='admitted_exploratory'
    assert plan['resource_estimate']['native_launches']==3
    assert plan['resource_estimate']['maximum_reserved_seconds']==360
    assert plan['analysis']==power_request['analysis']
    assert amplifier.analysis_plan(power_request)['blockers'][0]['code']=='FRESH_BUDGET_REQUIRED'
    for key in ('available_powers_dbm','load_gamma'):
        bad=deepcopy(power_request);bad['analysis'].pop(key)
        with pytest.raises(ValueError):amplifier.analysis_plan(bad)
    for field,value in [('extra',1),('available_powers_dbm',[-50,-40]),('cycles',True),
        ('load_gamma',{'re':1.,'im':0.})]:
        bad=deepcopy(power_request);bad['analysis'][field]=value
        with pytest.raises(ValueError):nonlinear.settings(bad)


def test_deck_keeps_fixture_binding_port_current_sign_and_reactive_load(power_request):
    deck=nonlinear.compile_deck(power_request,power_dbm=-50)
    assert 'VT0 COLLECTOR_FEED COLLECTOR 0' in deck and 'VIP INPUT_FEED RF_IN 0' in deck
    assert 'VOP OUTPUT_FEED RF_OUT 0' in deck and 'RLOAD OUTPUT_FEED 0 50' in deck
    assert float(next(line.split()[3] for line in deck.splitlines() if line.startswith('CQ ')))==pytest.approx(40e-15)
    assert 'npn13G2 Nx=10' in deck and '60000000000' in deck
    power_request['analysis']['load_gamma']={'re':0,'im':.2}
    assert 'LLOAD LOAD_REACTIVE 0' in nonlinear.compile_deck(power_request)
    power_request['analysis']['load_gamma']['im']=-.2
    assert 'CLOAD LOAD_REACTIVE 0' in nonlinear.compile_deck(power_request)


def test_rms_dft_and_wave_signs_recover_known_power(power_request):
    p=nonlinear.summarize_waveform(waveform(power_request),power_request,-50)
    assert p['net_input_fundamental_w']==pytest.approx(.001**2/(2*50),rel=1e-12)
    assert p['output_fundamental_w']==pytest.approx(.01**2/(2*50),rel=1e-12)
    assert p['fundamental_pae']==pytest.approx((1e-6-1e-8)/p['dc_power_w'])
    assert p['transfer_phase_rad']==pytest.approx(.2,abs=1e-10)
    assert p['performance_valid'] and p['settling_passed']
    assert p['harmonics'][1]['frequency_within_retained_measured_coverage'] is False
    assert p['circuit_heat_balance_w']==pytest.approx(p['dc_power_w']+1e-8-1e-6)
    result=nonlinear.assemble_result(power_request,[p,p],{},stop_reason=None)
    assert len(result['metrics'])==8 and result['evidence']['physical_qualified'] is False


def test_stress_and_drift_do_not_become_valid_efficiency(power_request):
    p=nonlinear.summarize_waveform(waveform(power_request,stress=True),power_request,-50)
    assert not p['performance_valid'] and p['fundamental_pae'] is None
    assert p['device_extrema']['vce_v'][1]>1.6
    p=nonlinear.summarize_waveform(waveform(power_request,drift=True),power_request,-50)
    assert not p['settling_passed'] and p['fundamental_efficiency'] is None
    raw=waveform(power_request);raw['time'][20]=raw['time'][19]
    with pytest.raises(ValueError,match='Unordered'):nonlinear.summarize_waveform(raw,power_request,-50)


def test_compression_requires_reference_and_resolved_bracket():
    def point(p,g):return {'available_source_power_dbm':p,'transducer_gain_db':g,'performance_valid':True}
    values=[point(-50,10),point(-47,10.02),point(-44,9.5),point(-41,8.8)]
    result=nonlinear.compression(values)
    assert result['input_p1db_dbm']==pytest.approx(-44+3*(9.5-9.01)/.7)
    assert result['status']=='interpolated_needs_refinement' and result['local_refinement_required']
    values[-1]['performance_valid']=False
    assert nonlinear.compression(values)['input_p1db_dbm'] is None


def test_no_allocation_never_calls_native(power_request,tmp_path,monkeypatch):
    def forbidden(*a,**kw):raise AssertionError('Unadmitted native launch')
    monkeypatch.setattr(nonlinear.native_boundary,'execute_native',forbidden)
    from metaclaw_solvers.rfic_array.records import Blocked
    with pytest.raises(Blocked):amplifier.evaluate(power_request,tmp_path/'run',ledger=None)
    assert not (tmp_path/'run').exists()


def test_explicit_startup_keeps_ac_reference_and_final_sinusoid(power_request):
    original=nonlinear.compile_deck(power_request)
    power_request['analysis']['startup_cycles']=8
    assert nonlinear.compile_deck(power_request)==original
    deck=nonlinear.compile_deck(power_request,power_dbm=-50)
    source=next(line for line in deck.splitlines() if line.startswith('BEXC '))
    assert 'sin(' in source and 'cos(' in source and '? ' in source
    assert 'reltol=1e-9 abstol=1e-15 vntol=1e-12' in deck
    duration=8/60e9;f=60e9;amplitude=.002
    # Mathematical source envelope has no amplitude/phase offset after startup.
    time=np.arange(448*256,512*256)/(f*256)
    envelope=np.where(time<duration,(1-np.cos(np.pi*time/duration))/2,1.)
    drive=amplitude*np.sin(2*np.pi*f*time)*envelope
    phasor=math.sqrt(2)*np.mean(drive*np.exp(-2j*np.pi*f*time))
    assert phasor==pytest.approx(-1j*amplitude/math.sqrt(2),abs=1e-14)


def test_partial_native_output_cannot_replay_as_completed(power_request,tmp_path):
    from metaclaw_core import yaml_io
    yaml_io.write_yaml(tmp_path/'request.yaml',power_request)
    stage=tmp_path/'bias-ac';stage.mkdir()
    (stage/'circuit.cir').write_text(nonlinear.compile_deck(power_request),encoding='ascii')
    with pytest.raises(ValueError,match='Completed native receipt'):
        nonlinear.replay(power_request,tmp_path)


def test_ac_mismatch_invalidates_even_settled_waveform(power_request):
    ac={'v(rf_out)':np.array([1.+0j])}
    point=nonlinear._point(waveform(power_request),power_request,-50,ac,first=True)
    assert point['settling_passed'] and not point['performance_valid']
    assert point['invalid_reason']=='LOW_DRIVE_AC_MISMATCH'


def test_refinement_needs_distinct_resolution_same_design_and_complex_phase(power_request):
    p=nonlinear.summarize_waveform(waveform(power_request),power_request,-50)
    second=deepcopy(p);second['available_source_power_dbm']=-47
    coarse=nonlinear.assemble_result(power_request,[p,second],{},stop_reason=None)
    with pytest.raises(ValueError,match='twice'):
        nonlinear.compare_resolution(coarse,coarse)
    fine=deepcopy(coarse)
    fine['analysis_plan']['analysis'].update(steps_per_cycle=128,cycles=1024)
    assert nonlinear.compare_resolution(coarse,fine)['passed']
    fine['nonlinear']['points'][0]['voltage_rms_v'][1]['re']+=.001
    assert not nonlinear.compare_resolution(coarse,fine)['passed']


def test_numerical_policy_is_closed_and_preserves_legacy_decks(power_request):
    legacy=nonlinear.compile_deck(power_request,power_dbm=-50)
    power_request['analysis']['numerical_policy']='legacy_strict'
    assert nonlinear.compile_deck(power_request,power_dbm=-50)==legacy
    power_request['analysis']['numerical_policy']='strict_iterations_v1'
    isolated=nonlinear.compile_deck(power_request,power_dbm=-50)
    assert 'reltol=1e-9 abstol=1e-15 vntol=1e-12' in isolated and 'itl4=150' in isolated
    for policy,relative in [('transient_reference_v1','1e-6'),('transient_refined_v1','1e-7')]:
        power_request['analysis']['numerical_policy']=policy
        deck=nonlinear.compile_deck(power_request,power_dbm=-50)
        assert f'reltol={relative}' in deck and 'method=trap maxord=2 trtol=7' in deck
        assert [x for x in deck.splitlines() if not x.startswith('.options ')]==[x for x in legacy.splitlines() if not x.startswith('.options ')]
    for invalid in (None,{},True,'automatic','gear'):
        power_request['analysis']['numerical_policy']=invalid
        with pytest.raises(ValueError,match='Unknown numerical_policy'):nonlinear.settings(power_request)


def test_tolerance_comparison_is_independent_and_fail_closed(power_request):
    power_request['analysis']['numerical_policy']='transient_reference_v1'
    p=nonlinear.summarize_waveform(waveform(power_request),power_request,-50)
    p['low_drive_ac_relative_complex_error']=.001
    second=deepcopy(p);second['available_source_power_dbm']=-47
    reference=nonlinear.assemble_result(power_request,[p,second],{},stop_reason=None)
    fine=deepcopy(reference);fine['analysis_plan']['analysis']['numerical_policy']='transient_refined_v1'
    result=nonlinear.compare_numerical_policy(reference,fine)
    assert result['passed'] and not result['time_step_convergence_checked']
    with pytest.raises(ValueError,match='pair'):nonlinear.compare_numerical_policy(reference,reference)
    bad=deepcopy(fine);bad['analysis_plan']['analysis']['steps_per_cycle']=128
    with pytest.raises(ValueError,match='identical'):nonlinear.compare_numerical_policy(reference,bad)
    bad=deepcopy(fine);bad['nonlinear']['points'].pop()
    with pytest.raises(ValueError,match='Complete'):nonlinear.compare_numerical_policy(reference,bad)
    for field,value in [('low_drive_ac_relative_complex_error',.03),('settling_passed',False),('model_limit_violations',['stress'])]:
        bad=deepcopy(fine);bad['nonlinear']['points'][0][field]=value
        with pytest.raises(ValueError):nonlinear.compare_numerical_policy(reference,bad)
    bad=deepcopy(fine);bad['nonlinear']['points'][0]['output_fundamental_w']=math.nan
    with pytest.raises(ValueError,match='Nonfinite'):nonlinear.compare_numerical_policy(reference,bad)
    fine['nonlinear']['points'][0]['voltage_rms_v'][1]['re']+=.001
    assert not nonlinear.compare_numerical_policy(reference,fine)['passed']


def test_historical_native_requests_still_compile_identical_decks():
    from pathlib import Path
    from metaclaw_core import yaml_io
    root=Path(__file__).resolve().parents[4]/'research/artifacts/rfic-array4x4-nonlinear-pilot-20261002'
    if not root.is_dir():pytest.skip('Retained native evidence not installed')
    for case in (root,root/'prospective-startup-08'):
        request=yaml_io.read_yaml(case/'run-01/request.yaml')
        for stage,power in [('bias-ac',None),('power-00',-50)]:
            assert nonlinear.compile_deck(request,power_dbm=power)==(case/'run-01'/stage/'circuit.cir').read_text(encoding='ascii')


def test_single_point_numerical_qualification_is_explicit_and_not_optimizer_evidence(power_request,fake_ledger):
    power_request['analysis']['available_powers_dbm']=[-50]
    with pytest.raises(ValueError,match='2..16'):nonlinear.settings(power_request)
    power_request['analysis'].update(purpose='numerical_qualification',numerical_policy='transient_reference_v1')
    plan=nonlinear.analysis_plan(power_request,ledger_allocation=fake_ledger({nonlinear.FAMILY:2}).allocation)
    assert plan['resource_estimate']['native_launches']==2
    assert plan['resource_estimate']['maximum_reserved_seconds']==240
    point=nonlinear.summarize_waveform(waveform(power_request),power_request,-50)
    point['low_drive_ac_relative_complex_error']=.001
    reference=nonlinear.assemble_result(power_request,[point],{},stop_reason=None)
    assert point['performance_valid']
    assert all(m['validity']=='invalid' and m['value'] is None for m in reference['metrics'])
    refined=deepcopy(reference);refined['analysis_plan']['analysis']['numerical_policy']='transient_refined_v1'
    assert nonlinear.compare_numerical_policy(reference,refined)['passed']
    resolution=deepcopy(refined);resolution['analysis_plan']['analysis'].update(cycles=1024,steps_per_cycle=128)
    assert nonlinear.compare_resolution(refined,resolution)['passed']
    assert reference['nonlinear']['compression']['input_p1db_dbm'] is None
    for field,value in [('purpose','optimization'),('available_powers_dbm',[-50,-47]),('numerical_policy','legacy_strict')]:
        bad=deepcopy(power_request);bad['analysis'][field]=value
        with pytest.raises(ValueError):nonlinear.settings(bad)


def test_qualification_sequence_stops_on_comparison_failure_without_third_run(power_request,fake_ledger,tmp_path,monkeypatch):
    power_request['analysis'].update(purpose='numerical_qualification',available_powers_dbm=[-50],
        startup_cycles=8,numerical_policy='transient_reference_v1')
    conditions=nonlinear.qualification_requests(power_request)
    assert len(conditions)==3 and sum(c['maximum_native_launches'] for c in conditions)==6
    calls=[]
    def evaluate(request,path,**kwargs):
        calls.append(request)
        point=nonlinear.summarize_waveform(waveform(request),request,-50)
        point['low_drive_ac_relative_complex_error']=.001
        if len(calls)==2:point['dc_power_w']*=1.1
        return nonlinear.assemble_result(request,[point],{},stop_reason=None)
    monkeypatch.setattr(nonlinear,'evaluate',evaluate)
    state=nonlinear.evaluate_qualification(power_request,tmp_path/'study',ledger=fake_ledger({nonlinear.FAMILY:6}))
    assert len(calls)==2 and state['reason']=='RESIDUAL_TOLERANCE_SENSITIVITY'
    assert not state['optimizer_metrics_promoted'] and (tmp_path/'study/qualification-summary.yaml').is_file()
    with pytest.raises(ValueError,match='six-operation'):
        nonlinear.evaluate_qualification(power_request,tmp_path/'unadmitted',ledger=fake_ledger({nonlinear.FAMILY:3}))
    assert not (tmp_path/'unadmitted').exists()


def test_explicit_partial_campaign_preserves_bound_and_never_promises_full_sweep(power_request,fake_ledger):
    power_request['analysis']['available_powers_dbm']=list(range(-50,-10,3))+[-10]
    allocation=deepcopy(fake_ledger({nonlinear.FAMILY:16}).allocation);allocation['total_seconds']=275
    assert nonlinear.analysis_plan(power_request,ledger_allocation=allocation)['blockers']
    power_request['analysis']['budget_mode']='stop_at_aggregate_limit'
    plan=nonlinear.analysis_plan(power_request,ledger_allocation=allocation)
    assert not plan['blockers'] and plan['resource_estimate']['maximum_reserved_seconds']==275
    assert plan['resource_estimate']['native_launches']==16
