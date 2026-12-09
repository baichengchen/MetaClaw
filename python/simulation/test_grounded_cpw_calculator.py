
from metaclaw_core import yaml_io

from pathlib import Path
import pytest
from rf_calc import CALCULATORS, calculate


def yaml_body(response):
    assert response.mimetype == "application/yaml"
    return yaml_io.loads(response.data)


def test_named_dispatch_and_missing_units_do_not_invent_stackup():
    result=calculate('GCPW width=1.5mm gap=0.3mm height=1.6mm er=4.4')
    assert 30<result['Z0_ohm']<100
    assert result['status']=='calculated'
    missing=calculate('GCPW width1.5 gap0.3')
    assert missing['status']=='needs_input' and 'Z0_ohm' not in missing
    assert 'grounded_coplanar_waveguide' in CALCULATORS
    assert 'grounded_coplanar_synthesis' in CALCULATORS


def test_unknown_query_without_model_keeps_fixed_forms_available(monkeypatch):
    from simulation import rf_calculator_interpreter as interpreter
    monkeypatch.setattr(interpreter, 'lm_status', lambda: {'configured': False})
    result=calculate('please explain what I should enter')
    assert result['status']=='needs_model'
    assert 'local model or a connected LM service' in result['message']
    assert 'fixed input forms' in result['message']


def test_structured_analysis_and_inverse_travel_through_actual_http_route():
    import app
    client=app.app.test_client()
    for calculator,params in [
        ('grounded_coplanar_waveguide',{'width_mm':1.5,'gap_mm':.3,'height_mm':1.6,'eps_r':4.4}),
        ('grounded_coplanar_synthesis',{'target_ohm':50,'gap_mm':.3,'height_mm':1.6,'eps_r':4.4,'solve_for':'width'}),
    ]:
        response=client.post('/api/calc',data=yaml_io.dumps({'calculator':calculator,'params':params}), content_type="application/yaml")
        assert response.status_code==200
        result=yaml_body(response)['result']
        assert result['Z0_ohm']>0 and result['inputs']['gap_mm']==.3
        if 'synthesis' in result:assert result['Z0_ohm']==pytest.approx(50,rel=1e-9)
    response=client.post('/api/calc',data=yaml_io.dumps({'calculator':'grounded_coplanar_waveguide','params':{'width_mm':0,'gap_mm':.3,'height_mm':1.6,'eps_r':4.4}}), content_type="application/yaml")
    assert response.status_code==422


def test_calculator_remains_reachable_without_retired_pages():
    root=Path(__file__).parent
    template=(root/'templates/calc.html').read_text(encoding='utf8')
    script=(root/'static/rf-calculator.js').read_text(encoding='utf8')
    assert 'id="gcpwForm"' in template and 'name="unit"' in template
    assert 'grounded_coplanar_synthesis' in script and 'params' in script
    assert '/twin' not in template
    assert 'innerHTML' not in script and 'textContent' in script


@pytest.mark.parametrize('params,error', [
    ({'gap_mm':.3,'height_mm':1.6,'eps_r':4.4}, 'width_mm'),
    ({'width_mm':0,'gap_mm':.3,'height_mm':1.6,'eps_r':4.4}, 'width_mm'),
    ({'width_mm':1.5,'gap_mm':-.3,'height_mm':1.6,'eps_r':4.4}, 'gap_mm'),
    ({'width_mm':1.5,'gap_mm':.3,'height_mm':None,'eps_r':4.4}, 'height_mm'),
    ({'width_mm':1.5,'gap_mm':.3,'height_mm':1.6,'eps_r':.9}, 'eps_r'),
])
def test_http_invalid_and_missing_inputs_return_actionable_errors(params,error):
    import app
    response=app.app.test_client().post('/api/calc',data=yaml_io.dumps({
        'calculator':'grounded_coplanar_waveguide','params':params}), content_type="application/yaml")
    payload=yaml_body(response)
    assert response.status_code==422
    assert payload['success'] is False and error in payload['error']
    assert 'result' not in payload


def test_http_unreachable_inverse_never_returns_a_clipped_result():
    import app
    response=app.app.test_client().post('/api/calc',data=yaml_io.dumps({
        'calculator':'grounded_coplanar_synthesis',
        'params':{'target_ohm':10000,'gap_mm':.3,'height_mm':1.6,
                  'eps_r':4.4,'solve_for':'width'}}), content_type="application/yaml")
    payload=yaml_body(response)
    assert response.status_code==422
    assert payload['success'] is False and 'not reachable' in payload['error']
    assert 'result' not in payload


def test_http_query_units_missing_inputs_and_changed_geometry():
    import app
    client=app.app.test_client()
    results=[]
    for query in ['GCPW width=1.27mm gap=.254mm height=.508mm er=3.55',
                  'GCPW width=50mil gap=10mil height=20mil er=3.55',
                  'GCPW width=1mm gap=.254mm height=.508mm er=3.55']:
        response=client.post('/api/calc',data=yaml_io.dumps({'query':query}), content_type="application/yaml")
        assert response.status_code==200 and yaml_body(response)['success'] is True
        results.append(yaml_body(response)['result'])
    assert results[0]['Z0_ohm']==pytest.approx(results[1]['Z0_ohm'],rel=1e-12)
    assert results[2]['inputs']['width_mm']==1
    assert results[2]['Z0_ohm']>results[0]['Z0_ohm']
    response=client.post('/api/calc',data=yaml_io.dumps({'query':'GCPW width=1mm er=3.55'}), content_type="application/yaml")
    result=yaml_body(response)['result']
    assert response.status_code==200 and result['status']=='needs_input'
    assert set(result['missing_inputs'])=={'gap_mm','height_mm'}
    assert 'Z0_ohm' not in result
