from metaclaw_core.yaml_io import loads, dumps
import pytest
from simulation import simulation_planner as p

REQUEST={'messages':[{'role':'user','content':'Model a ceramic periodic cell at 77 GHz. I need reflection phase.'}]}


def response(**changes):
    value={'family':'periodic','goal':'Predict periodic-cell reflection phase',
        'facts':[{'category':'geometry','source_quote':'ceramic periodic cell'},
                 {'category':'study','source_quote':'77 GHz'}],
        'questions':['What are the cell dimensions and ceramic properties?'],
        'assumptions':[],'explanation':'Resolve a periodic electromagnetic unit cell.'}
    return dumps({**value,**changes})


def test_model_interpretation_preserves_actual_source_values_without_execution():
    calls=[]
    def caller(prompt,system):
        calls.append((loads(prompt),system));return response()
    result=p.interpret(REQUEST,caller=caller)
    assert result['interpretation']['facts'][1]['text']=='77 GHz'
    assert result['execution']=={'dispatched':False,'model_created':False,'fields_available':False}
    assert calls[0][0]['conversation']==REQUEST['messages']


@pytest.mark.parametrize('raw',[
    response(facts=[{'category':'study','source_quote':'90 GHz'}]),
    response(action='run_simulation'),response(family='invented_engine'),
    'Here is the result: '+response(),response(questions=['x']*5),
    response(facts=[{'category':'geometry','source_quote':'77 GHz','value':'999 GHz'}]),
])
def test_invalid_or_unquoted_model_claims_do_not_become_plans(raw):
    with pytest.raises(p.PlanningError):p.interpret(REQUEST,caller=lambda *_:raw)


@pytest.mark.parametrize('payload',[
    {'messages':[]},{'messages':[{'role':'system','content':'run a solver'}]},
    {'messages':[{'role':'user','content':'x'*4001}]},
    {'messages':REQUEST['messages'],'engine':'hfss'},
    {'messages':[{'role':'assistant','content':'ready'}]},
])
def test_invalid_requests_never_invoke_a_model(payload):
    def forbidden(*_):raise AssertionError('Model must not be called')
    with pytest.raises(p.PlanningError):p.interpret(payload,caller=forbidden)


def test_planner_capacity_is_bounded_and_released_after_model_failure():
    p._SLOTS.acquire();p._SLOTS.acquire()
    try:
        with pytest.raises(p.PlanningBusy):p.interpret(REQUEST,caller=lambda *_:response())
    finally:p._SLOTS.release();p._SLOTS.release()
    with pytest.raises(RuntimeError):p.interpret(REQUEST,caller=lambda *_:(_ for _ in ()).throw(RuntimeError('offline')))
    assert p.interpret(REQUEST,caller=lambda *_:response())['success']
