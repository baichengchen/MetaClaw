from copy import deepcopy
import math

import numpy as np
import pytest

from metaclaw_solvers.flexible_antenna import frequency_sweep as fs


def port(z, frequency=2e9, q=0.):
    # Independent 50-ohm, +1 sqrt(W) peak port algebra for control fixtures.
    current = 20/(z+50)
    voltage = z*current
    return {"voltage_v": voltage, "current_a": current, "z_in_ohm": z,
            "s11": (z-50)/(z+50), "accepted_power_w": .5*(voltage*current.conjugate()).real,
            "true_relative_residual": 1e-12,
            "diagnostics": {"frequency_hz": frequency, "curvature_m_inv": q,
                            "postprocessing": "port_only", "fields_computed": False,
                            "radiation_computed": False}}


@pytest.mark.parametrize('frequencies', [(), (2e9,), (3e9,2e9), (2e9,2e9),
    (float('nan'),3e9), (2e9,float('inf')), (.999e9,2e9), (2e9,4.001e9),
    (True,2e9), tuple(np.linspace(1e9,4e9,42))])
def test_invalid_frequency_request(frequencies):
    with pytest.raises(ValueError):
        fs.FrequencySweepRequest('wire',15,frequencies)


@pytest.mark.parametrize('state', [True,-1,31,15.,None])
def test_invalid_state(state):
    with pytest.raises(ValueError): fs.FrequencySweepRequest('wire',state)


def test_stream_and_frozen_request_identity(monkeypatch):
    request=fs.FrequencySweepRequest('wire',30,[2e9,2.4e9,3e9])
    calls=[];events=[]
    def solve(req,f,cancel,progress):
        calls.append((req.curvature_m_inv,f))
        progress({'phase':'assembly','unknowns':115,'elapsed_s':.1})
        return port(50+1j*(f/1e9-2.5)*50,f,req.curvature_m_inv)
    monkeypatch.setattr(fs,'_solve_sample',solve)
    result=fs.run_frequency_sweep(request,emit=events.append)
    assert result['status']=='completed' and result['summary']['complete']
    assert calls==[(40.,2e9),(40.,2.4e9),(40.,3e9)]
    assert [e['type'] for e in events].count('sample_completed')==3
    assert events[0]['type']=='started' and events[-1]['type']=='completed'
    assert result['samples'][0]['converged'] is True
    assert result['samples'][0]['status']=='computed_unqualified'
    assert events[2]['progress']['phase']=='assembly'
    assert events[2]['point_index']==0
    result['samples'][0]['s11'][0]=100
    assert events[3]['sample']['s11'][0] != 100


def test_cancel_preserves_actual_completed_prefix_and_resume_skips_only_it(monkeypatch):
    request=fs.FrequencySweepRequest('wire',0,(2e9,2.4e9,3e9))
    calls=[]
    def solve(req,f,cancel,progress):
        calls.append(f)
        return port(70+20j,f,req.curvature_m_inv)
    monkeypatch.setattr(fs,'_solve_sample',solve)
    partial=fs.run_frequency_sweep(request,cancel=lambda:len(calls)==1)
    assert partial['status']=='cancelled' and len(partial['samples'])==1
    resumed=fs.run_frequency_sweep(request,completed_samples=partial['samples'])
    assert resumed['status']=='completed' and calls==[2e9,2.4e9,3e9]
    assert resumed['samples'][0]==partial['samples'][0]


def test_cancel_inside_numerics_never_emits_a_failed_iterate(monkeypatch):
    def stop(*a,**k): raise InterruptedError('actual interrupted assembly')
    monkeypatch.setattr(fs,'_solve_sample',stop)
    events=[]
    result=fs.run_frequency_sweep(fs.FrequencySweepRequest('printed',15),emit=events.append)
    assert result['status']=='cancelled' and result['samples']==[]
    assert not any(e['type']=='sample_completed' for e in events)


def test_numerical_failure_preserves_partial_event_and_propagates(monkeypatch):
    def fail(req,f,*a):
        if f>2e9: raise ArithmeticError('true residual rejected')
        return port(50-20j,f)
    monkeypatch.setattr(fs,'_solve_sample',fail)
    events=[]
    with pytest.raises(ArithmeticError,match='true residual'):
        fs.run_frequency_sweep(fs.FrequencySweepRequest('wire',15),emit=events.append)
    assert events[-1]['type']=='failed'
    assert len(events[-1]['result']['samples'])==1
    assert not events[-1]['result']['summary']['complete']


@pytest.fixture
def sample(monkeypatch):
    monkeypatch.setattr(fs,'_solve_sample',lambda req,f,*a:port(70+20j,f,req.curvature_m_inv))
    req=fs.FrequencySweepRequest('wire',15)
    return req,fs.run_frequency_sweep(req)['samples'][0]


@pytest.mark.parametrize('key,value',[
    ('frequency_hz',2.1e9),('state_index',14),('curvature_m_inv',1.),
    ('point_index',True),('sample_id','bad'),('status','qualified'),('converged',1),
    ('scientifically_qualified',True),('solve_elapsed_s',0.),('solve_elapsed_s',float('nan')),
    ('true_relative_residual',1e-5),('accepted_power_w',-1.),('z_in_ohm',[50.,0.]),
    ('s11',[0.,0.]),('s11_db',0.),('current_a',[False,0.]),('voltage_v',[1e308,1e308]),
])
def test_reuse_rejects_bad_binding_and_port(sample,key,value):
    req,original=sample; altered=deepcopy(original);altered[key]=value
    with pytest.raises(ValueError): fs.validate_reusable_sample(req,altered)


def test_reuse_binds_exact_numerical_types_and_port_only_diag(sample):
    req,original=sample
    for alter in (
        lambda s:s['solver_policy']['parameters'].__setitem__('quadrature_rtol',1e-5),
        lambda s:s['solver_policy'].__setitem__('scientifically_qualified',0),
        lambda s:s['diagnostics'].__setitem__('frequency_hz',3e9),
        lambda s:s['diagnostics'].__setitem__('radiation_computed',True)):
        changed=deepcopy(original);alter(changed)
        with pytest.raises(ValueError): fs.validate_reusable_sample(req,changed)


def test_reuse_rejects_nonfinite_or_oversized_diagnostics_and_extra_payload(sample):
    req,original=sample
    for value in (float('nan'), 'x'*17000):
        changed=deepcopy(original);changed['diagnostics']['extra']=value
        with pytest.raises(ValueError): fs.validate_reusable_sample(req,changed)
    changed=deepcopy(original);changed['E_v_per_m']=[0.,0.,0.]
    with pytest.raises(ValueError,match='unexpected'):
        fs.validate_reusable_sample(req,changed)


def test_resume_rejects_holes_before_solving(sample,monkeypatch):
    req,original=sample
    altered=deepcopy(original);altered.update(point_index=1,frequency_hz=req.frequencies_hz[1])
    altered['diagnostics']['frequency_hz']=altered['frequency_hz']
    monkeypatch.setattr(fs,'_solve_sample',lambda *a:pytest.fail('must reject prefix before solve'))
    with pytest.raises(ValueError,match='contiguous'):
        fs.run_frequency_sweep(req,completed_samples=[altered])


def test_reactance_estimate_is_separate_from_sampled_match_and_partial_boundary(monkeypatch):
    values=[100-20j,50+10j,80+20j]
    req=fs.FrequencySweepRequest('wire',15,(2e9,2.5e9,3e9))
    monkeypatch.setattr(fs,'_solve_sample',lambda req,f,*a:port(values[req.frequencies_hz.index(f)],f))
    result=fs.run_frequency_sweep(req)
    summary=result['summary']
    assert summary['best_sampled_match']['frequency_hz']==2.5e9
    assert not summary['best_sampled_match']['at_sweep_boundary']
    crossing=summary['reactance_zero_crossings'][0]
    assert crossing['kind']=='linear_interpolation'
    assert crossing['frequency_hz']==pytest.approx(2e9+(.5e9*2/3))
    assert crossing['frequency_hz'] not in req.frequencies_hz
    partial=fs.summarize_samples(result['samples'][:2],total_point_count=3)
    assert not partial['best_sampled_match']['at_sweep_boundary']


def test_exact_zero_db_and_root_are_not_clamped_or_duplicated(monkeypatch):
    req=fs.FrequencySweepRequest('wire',15,(2e9,2.5e9,3e9))
    monkeypatch.setattr(fs,'_solve_sample',lambda req,f,*a:port(50+1j*(f-2.5e9)/1e7,f))
    result=fs.run_frequency_sweep(req)
    assert result['samples'][1]['s11_db'] is None
    assert result['summary']['reactance_zero_crossings']==[{
        'kind':'sample_zero','frequency_hz':2.5e9,'lower_frequency_hz':2.5e9,
        'upper_frequency_hz':2.5e9,'lower_point_index':1,'upper_point_index':1}]


def test_actual_wire_port_matches_unchanged_qualified_frequency_solver():
    from metaclaw_solvers.flexible_antenna.wire import solve_wire, WireDomainError
    full=solve_wire(0,points_m=None)
    ports=fs.solve_wire_port(0,2.4e9)
    for observed,expected in ((ports['s11'],full['s11']),
                              (ports['z_in_ohm'],full['impedance_ohm']),
                              (ports['accepted_power_w'],full['accepted_power_w'])):
        np.testing.assert_allclose(observed,expected,rtol=2e-13,atol=1e-13)
    assert ports['diagnostics']['fields_computed'] is False
    with pytest.raises(WireDomainError,match='fixed'):
        solve_wire(0,frequency_hz=3e9)


def test_actual_wire_sweep_uses_changed_operator_and_has_reactance_bracket():
    result=fs.run_frequency_sweep(fs.FrequencySweepRequest('wire',15,(2e9,2.4e9,3e9)))
    assert result['status']=='completed'
    z=[complex(*s['z_in_ohm']) for s in result['samples']]
    assert z[0].imag<0<z[-1].imag
    assert abs(z[0]-z[-1])>10
    assert all(s['true_relative_residual']<1e-8 for s in result['samples'])
    assert len(result['summary']['reactance_zero_crossings'])==1


def test_actual_small_printed_port_matches_full_solve_and_skips_postprocessing(monkeypatch):
    from metaclaw_solvers.flexible_antenna import surface
    kwargs=dict(max_step_m=.02,quadrature_order=2,frequency_hz=2.3e9,
                solve_method='dense',memory_budget_bytes=512*1024**2)
    full=surface.solve_surface(40,None,**kwargs)
    monkeypatch.setattr(surface,'radiation_pattern',lambda *a,**k:pytest.fail('port-only radiation'))
    monkeypatch.setattr(surface,'evaluate_fields',lambda *a,**k:pytest.fail('port-only fields'))
    ports=surface.solve_surface_port(40,**kwargs)
    assert isinstance(ports,surface.SurfacePortSolution)
    for name in ('port_voltage_v','port_current_a','input_impedance_ohm','s11','accepted_power_w'):
        np.testing.assert_allclose(getattr(ports,name),getattr(full,name),rtol=2e-12,atol=1e-12)
    assert ports.diagnostics['true_scaled_relative_residual']<=1e-6
    assert ports.diagnostics['postprocessing']=='port_only'
    assert not hasattr(ports,'radiation_power_w') and not hasattr(ports,'E_v_per_m')
    with pytest.raises(ValueError,match='observation'):
        surface.solve_surface(40,np.empty((0,3)),port_only=True,**kwargs)
