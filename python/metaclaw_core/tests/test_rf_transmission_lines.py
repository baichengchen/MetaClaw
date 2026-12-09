"""Independent quadrature, inverse closure, unit parsing, and invalid-input gates."""
import math
import pytest
from metaclaw_core.rf_transmission_lines import (
    grounded_coplanar_waveguide as cpw,
    synthesize_grounded_coplanar_waveguide as synthesize,
    parse_grounded_cpw_query as parse,
)


def elliptic_simpson(k):
    n = 8192
    step = math.pi/(2*n)
    def f(i):
        return 1/math.sqrt(1-k*k*math.sin(i*step)**2)
    return step/3*(f(0)+f(n)+sum((4 if i%2 else 2)*f(i) for i in range(1,n)))


@pytest.mark.parametrize("w,s,h,er", [(1.5,.3,1.6,4.4),(.25,.1,.508,3.55),(.4,.2,.8,1),(.2,.2,1,9.8)])
def test_matches_independent_equation_quadrature(w,s,h,er):
    k = w/(w+2*s)
    k1 = math.tanh(math.pi*w/(4*h))/math.tanh(math.pi*(w+2*s)/(4*h))
    r = elliptic_simpson(k)/elliptic_simpson(math.sqrt(1-k*k))
    r1 = elliptic_simpson(k1)/elliptic_simpson(math.sqrt(1-k1*k1))
    effective = (r+er*r1)/(r+r1)
    result=cpw(w,s,h,er)
    assert result['eps_eff'] == pytest.approx(effective,rel=1e-10)
    assert result['Z0_ohm'] == pytest.approx(60*math.pi/math.sqrt(effective)/(r+r1),rel=1e-10)


def test_thin_substrate_remains_finite_when_direct_tanh_rounds_to_one():
    result=cpw(5,.25,.01,4.4)
    assert 0 < result['Z0_ohm'] < 2
    assert 4 < result['eps_eff'] < 4.4


@pytest.mark.parametrize('dimension',['width','gap'])
@pytest.mark.parametrize('w,s,h,er', [(1.2,.25,.8,3.2),(.25,.1,.508,3.55)])
def test_inverse_returns_target_with_fixed_other_dimension(dimension,w,s,h,er):
    expected=cpw(w,s,h,er)
    fixed={'gap_mm':s} if dimension=='width' else {'width_mm':w}
    answer=synthesize(expected['Z0_ohm'],h,er,dimension,**fixed)
    assert answer['inputs'][dimension+'_mm'] == pytest.approx(expected['inputs'][dimension+'_mm'],rel=1e-8)
    assert answer['Z0_ohm'] == pytest.approx(expected['Z0_ohm'],rel=1e-9)
    with pytest.raises(ValueError,match='not reachable'):
        synthesize(10000,h,er,dimension,**fixed)


@pytest.mark.parametrize('unit,scale', [('mm',1),('mil',.0254),('um',.001),('m',1000)])
def test_equivalent_units_preserve_dimensions_and_impedance(unit,scale):
    expected=cpw(1.27,.254,.508,3.55)
    query=(f'GCPW width={1.27/scale:.15g}{unit} gap={.254/scale:.15g}{unit} '
           f'height={.508/scale:.15g}{unit} er=3.55')
    answer=parse(query)
    assert answer['status']=='calculated'
    assert answer['inputs']==pytest.approx(expected['inputs'],rel=1e-12)
    assert answer['Z0_ohm']==pytest.approx(expected['Z0_ohm'],rel=1e-12)
    assert answer['eps_eff']==pytest.approx(expected['eps_eff'],rel=1e-12)


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),0,-1,True,None,''])
def test_invalid_inputs_do_not_become_results(bad):
    with pytest.raises(ValueError): cpw(bad,.2,.8,3.2)


def test_named_units_and_synthesis_never_invent_missing_dimensions():
    a=parse('GCPW width=10mil gap=100um height=0.0008m er=3.2')
    assert a['inputs']=={'width_mm':.254,'gap_mm':.1,'height_mm':.8,'eps_r':3.2}
    missing=parse('grounded coplanar waveguide width=1mm er=3.2')
    assert missing['status']=='needs_input'
    assert set(missing['missing_inputs'])=={'height_mm','gap_mm'}
    assert 'Z0_ohm' not in missing
    answer=parse('GCPW find width for 50 ohm gap=.2mm height=.8mm er=3.2')
    assert answer['Z0_ohm']==pytest.approx(50,rel=1e-9)
    assert parse('wavelength 60 GHz') is None
