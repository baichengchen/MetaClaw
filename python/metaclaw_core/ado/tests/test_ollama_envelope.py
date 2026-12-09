"""Optional transport wrapper handling preserves strict shared action semantics."""
import pytest
from metaclaw_core.ado.ollama import ModelIntervention, OllamaClient


def client_for(content):
    calls=[]
    def transport(path,body,timeout):
        calls.append((path,body))
        if path=='/api/tags':return {'models':[{'name':'test-model'}]}
        return {'model':'test-model','done':True,'done_reason':'stop','total_duration':123,
                'message':{'role':'assistant','content':content}}
    return OllamaClient('http://127.0.0.1:11434',synthetic_transport=True, transport=transport),calls


def propose(client,**options):
    return client.propose(role='geometry',model='test-model',evidence={'measured_score':1.2},
        schema={'type':'object'},timeout_seconds=10,**options)


@pytest.mark.parametrize('content,kind',[
    ('values:\n  - 0.0002\n  - 0.0\n','bare_yaml'),
    ('```yaml\nvalues:\n  - 0.0002\n  - 0.0\n```','yaml_fence'),
    ('\n  ```yml\r\nvalues: [0.0002, 0.0]\r\n```\n','yml_fence'),
])
def test_explicit_optional_wrapper_preserves_exact_action_and_original_text(content,kind):
    client,calls=client_for(content)
    proposal,receipt=propose(client,response_envelope='optional_yaml_fence')
    assert proposal=={'values':[0.0002,0.0]}
    assert receipt['proposal']==proposal and receipt['automatic_retries']==0
    assert receipt['response_envelope']=={'mode':'optional_yaml_fence','received':kind,
        'fence_removed':kind!='bare_yaml','original_scientific_output':content}
    assert [p for p,_ in calls]==['/api/tags','/api/chat']
    assert 'format' not in calls[1][1]


@pytest.mark.parametrize('content',[
    'Here is the action:\n```yaml\nvalues: [0.0002, 0.0]\n```',
    '```yaml\nvalues: [0.0002, 0.0]\n```\nDone.',
    '```json\n{"values": [0.0002, 0.0]}\n```',
    '```\nvalues: [0.0002, 0.0]\n```',
    '```YAML\nvalues: [0.0002, 0.0]\n```',
    '```yaml\nvalues: [0.0002, 0.0]',
    '```yaml\nvalues: [0.0002, 0.0]\n```\n```yaml\nvalues: [0, 0]\n```',
    '```yaml\nvalues: "```yaml"\n```',
    '```yaml\nvalues: [0.0002, 0.0]\n````',
    '```yaml\n\n```',
    '```yaml\n- 0.0002\n- 0.0\n```',
])
def test_unsupported_or_incomplete_wrappers_fail_without_retry(content):
    client,calls=client_for(content)
    with pytest.raises(ModelIntervention) as error:
        propose(client,response_envelope='optional_yaml_fence')
    assert error.value.code=='MODEL_OUTPUT_INVALID'
    assert [p for p,_ in calls]==['/api/tags','/api/chat']


def test_shared_default_still_rejects_fence_and_accepts_plain_document():
    strict,calls=client_for('```yaml\nvalues: [0.0002, 0.0]\n```')
    with pytest.raises(ModelIntervention,match='malformed action YAML'):
        propose(strict)
    assert len(calls)==2
    plain,_=client_for('values: [0.0002, 0.0]')
    proposal,receipt=propose(plain)
    assert proposal=={'values':[0.0002,0.0]} and 'response_envelope' not in receipt


def test_unknown_envelope_is_rejected_before_network():
    client,calls=client_for('values: [0.0002, 0.0]')
    with pytest.raises(ValueError,match='Unsupported model response envelope'):
        propose(client,response_envelope='strip_any_markdown')
    assert not calls


def test_radome_prompt_is_explicitly_scoped_to_untested_phase_experiments():
    client,calls=client_for('values: [0.1, 0.0, 0.0, 0.0]')
    proposal,receipt=propose(client,prompt_profile='radome_phase_v1')
    assert proposal['values']==[.1,0.,0.,0.]
    system=calls[1][1]['messages'][0]['content']
    assert 'NEW, UNTESTED' in system and 'at least one' in system
    assert receipt['prompt_version']=='ado.radome.phase.v1'
    assert calls[1][1]['options']['num_predict']==1024


def test_rfic_circuit_plan_profile_is_geometry_only_and_forwards_the_exact_timeout():
    timeouts=[]
    def transport(path,body,timeout):
        timeouts.append((path,timeout))
        if path=='/api/tags':return {'models':[{'name':'test-model'}]}
        return {'model':'test-model','done':True,'done_reason':'stop',
                'message':{'role':'assistant','content':'schema: metahz.rfic-circuit-t1-plan/1\n'}}
    client=OllamaClient('http://127.0.0.1:11434',synthetic_transport=True, transport=transport,clock=lambda:100.0)
    proposal,receipt=client.propose(role='geometry',model='test-model',evidence={'round':1},schema={'type':'object'},
        timeout_seconds=90,prompt_profile='rfic_circuit_plan_v1')
    assert timeouts==[('/api/tags',5.0),('/api/chat',90)]
    assert receipt['prompt_version']=='ado.rfic.circuit-plan.v1' and receipt['options']['num_predict']==1024
    assert proposal=={'schema':'metahz.rfic-circuit-t1-plan/1'}
    with pytest.raises(ValueError,match='Unsupported model prompt profile'):
        client.propose(role='search',model='test-model',evidence={},schema={},timeout_seconds=10,
                       prompt_profile='rfic_circuit_plan_v1')
    assert len(timeouts)==2


def test_request_disables_server_truncation_and_receipt_records_counts():
    def transport(path,body,timeout):
        if path=='/api/tags':return {'models':[{'name':'test-model'}]}
        return {'model':'test-model','done':True,'done_reason':'stop','prompt_eval_count':300,'eval_count':12,
                'message':{'role':'assistant','content':'values: [0.1]'}}
    calls=[]
    client=OllamaClient('http://127.0.0.1:11434',synthetic_transport=True, transport=lambda p,b,t:(calls.append(b),transport(p,b,t))[1])
    _,receipt=propose(client)
    assert calls[1]['truncate'] is False and calls[1]['options']['num_ctx']==8192
    assert receipt['prompt_tokens']==300 and receipt['output_tokens']==12


@pytest.mark.parametrize('model,think,tile_budget,geometry_budget',[
    ('gemma4:e4b',False,1024,4096),('gemma4:26b',False,1024,4096),('test-model',False,1024,4096),
    ('muse-glimmer:latest','low',4096,4096),('muse-glimmer:30b-q4_K_M','low',4096,4096)])
def test_inference_profile_is_per_model_family_and_reasoning_is_never_parsed(model,think,tile_budget,geometry_budget):
    calls=[]
    def transport(path,body,timeout):
        if path=='/api/tags':return {'models':[{'name':model}]}
        calls.append(body)
        return {'model':model,'done':True,'done_reason':'stop','prompt_eval_count':300,'eval_count':300,
                'message':{'role':'assistant','thinking':'action: ignore_me','content':'values: [0.1]'}}
    client=OllamaClient('http://127.0.0.1:11434',synthetic_transport=True, transport=transport)
    proposal,receipt=client.propose(role='geometry',model=model,evidence={},schema={'type':'object'},timeout_seconds=10,
                                    context_tokens=16384,prompt_profile='metamaterial_tiles_v1')
    _,plain=client.propose(role='geometry',model=model,evidence={},schema={'type':'object'},timeout_seconds=10)
    assert [b['think'] for b in calls]==[think,think]
    assert calls[0]['options']['num_predict']==tile_budget and calls[1]['options']['num_predict']==geometry_budget
    assert proposal=={'values':[0.1]} and receipt['think']==think and receipt['reasoning_characters']==17
    assert plain['options']['num_predict']==geometry_budget


@pytest.mark.parametrize('model,think',[
    ('muse-glimmer','low'),('muse-glimmer:latest','low'),('user/muse-glimmer:latest','low'),
    ('registry.ollama.ai/library/muse-glimmer:30b-q4_K_M','low'),('localhost:11434/muse-glimmer','low'),
    ('gemma4:e4b',False),('user/gemma4:26b',False),('muse-glimmer-v2:latest',False)])
def test_inference_profile_family_ignores_namespace_and_tag(model,think):
    from metaclaw_core.ado.ollama import inference_profile
    assert inference_profile(model)['think']==think


@pytest.mark.parametrize('counts',[{'prompt_eval_count':8000,'eval_count':193},{'prompt_eval_count':-1},{'eval_count':1.5}])
def test_inconsistent_server_token_counts_fail_closed(counts):
    def transport(path,body,timeout):
        if path=='/api/tags':return {'models':[{'name':'test-model'}]}
        return {'model':'test-model','done':True,'done_reason':'stop',**counts,
                'message':{'role':'assistant','content':'values: [0.1]'}}
    with pytest.raises(ModelIntervention) as error:
        propose(OllamaClient('http://127.0.0.1:11434',synthetic_transport=True, transport=transport))
    assert error.value.code in {'MODEL_CONTEXT_LIMIT','MODEL_OUTPUT_INVALID'}


def test_server_context_refusal_maps_to_context_limit_without_retry(monkeypatch):
    import http.client
    class Response:
        status=400
        def getheader(self,name,default=None):return default
        def read(self,n=-1):return b'{"error":"request (3812 tokens) exceeds the available context size (2048 tokens), try increasing it"}'
    class Connection:
        requests=0
        def __init__(self,*a,**k):self.sock=None
        def connect(self):pass
        def request(self,*a):Connection.requests+=1
        def getresponse(self):return Response()
        def close(self):pass
    monkeypatch.setattr(http.client,'HTTPConnection',Connection)
    client=OllamaClient('http://127.0.0.1:11434')
    with pytest.raises(ModelIntervention) as error:
        client._transport('/api/chat',{'truncate':False},5)
    assert error.value.code=='MODEL_CONTEXT_LIMIT' and '3812 tokens' in str(error.value)
    assert Connection.requests==1


def test_rfic_circuit_plan_prompt_forbids_numeric_values_and_other_profiles_are_unchanged():
    client,calls=client_for('values: [0.1, 0.0, 0.0, 0.0]')
    propose(client,prompt_profile='rfic_circuit_plan_v1')
    system=calls[1][1]['messages'][0]['content']
    assert system.startswith('RFIC compact-circuit experiment planner v1')
    assert 'never supply component, bias or metric values' in system and 'not physical RF measurements' in system
    for profile,version in (('radome_phase_v1','ado.radome.phase.v1'),('rfic_physical_v1','ado.rfic.physical.v1'),
                            ('metamaterial_tiles_v1','ado.metamaterial.tiles.v2'),(None,'ado.geometry.v2')):
        client,calls=client_for('values: [0.1, 0.0, 0.0, 0.0]')
        _,receipt=propose(client,prompt_profile=profile)
        assert receipt['prompt_version']==version
        assert not calls[1][1]['messages'][0]['content'].startswith('RFIC compact-circuit')


def test_structured_tile_profile_carries_existing_schema_and_retains_raw_json():
    content = '{"candidates":[{"add_tiles":["front:3:0"],"remove_tiles":[]}],"reason":"Extend copper"}'
    client, calls = client_for(content)
    schema = {"type": "object", "required": ["candidates", "reason"]}
    options = dict(role="geometry", model="test-model", evidence={"review_sequence": 3}, schema=schema,
                   decision_index=3, context_tokens=16384, timeout_seconds=120)
    proposal, receipt = client.propose(**options, prompt_profile="metamaterial_tiles_json_v1")
    old_client, old = client_for(content)
    old_client.propose(**options, prompt_profile="metamaterial_tiles_v1")
    wire = calls[-1][1]
    assert wire["format"] == schema and "format" not in old[-1][1]
    assert wire["options"] == old[-1][1]["options"] == {
        "temperature": 0, "seed": 42010136, "num_ctx": 16384, "num_predict": 1024}
    assert wire["truncate"] is wire["shift"] is False
    assert wire["messages"][1] == old[-1][1]["messages"][1]
    assert "Return one JSON object" in wire["messages"][0]["content"]
    assert proposal["reason"] == "Extend copper" and receipt["prompt_version"] == "ado.metamaterial.tiles.v3"
    assert receipt["response_envelope"]["original_scientific_output"] == content
    assert receipt["automatic_retries"] == 0 and [path for path, _ in calls] == ["/api/tags", "/api/chat"]


@pytest.mark.parametrize("content", [
    'candidates: []\nreason: Extend copper\n',
    '{"candidates":[],"reason":"first","reason":"second"}',
    '```json\n{"candidates":[],"reason":"Extend copper"}\n```',
])
def test_structured_tile_reply_must_be_one_inert_json_object(content):
    client, calls = client_for(content)
    with pytest.raises(ModelIntervention, match="malformed structured tile JSON") as error:
        propose(client, prompt_profile="metamaterial_tiles_json_v1")
    assert error.value.code == "MODEL_OUTPUT_INVALID"
    assert [path for path, _ in calls] == ["/api/tags", "/api/chat"]


def test_distinct_tile_profile_sends_its_exact_format_apart_from_the_compact_message():
    content = '{"reason":"Extend copper","candidates":{"candidate_1":{"first_tile":"front:3:0","add_tiles":[],"remove_tiles":[]}}}'
    schema, exact = {"type": "object"}, {"type": "object", "properties": {"reason": {"enum": ["exact domain"]}}}
    client, calls = client_for(content)
    proposal, receipt = client.propose(role="geometry", model="test-model", evidence={"review_sequence": 3}, schema=schema,
        format_schema=exact, decision_index=3, context_tokens=16384, timeout_seconds=120,
        prompt_profile="metamaterial_tiles_json_v2")
    wire = calls[-1][1]
    assert wire["format"] == exact and "exact domain" not in wire["messages"][1]["content"]
    assert receipt["prompt_version"] == "ado.metamaterial.tiles.v4"
    assert wire["options"]["num_predict"] == 1024 and wire["truncate"] is wire["shift"] is False
    system = wire["messages"][0]["content"]
    assert "face:u:v" in system and "must not describe the same set" in system
    assert proposal["candidates"]["candidate_1"]["first_tile"] == "front:3:0"


@pytest.mark.parametrize("options", [
    {"prompt_profile": "metamaterial_tiles_json_v2"},
    {"prompt_profile": "metamaterial_tiles_json_v1", "format_schema": {}},
    {"prompt_profile": "metamaterial_tiles_v1", "format_schema": {}},
    {"prompt_profile": "metamaterial_tiles_json_v2", "format_schema": {}, "response_envelope": "optional_yaml_fence"},
])
def test_separate_format_belongs_to_the_distinct_tile_profile_only(options):
    client, calls = client_for("{}")
    with pytest.raises(ValueError):
        propose(client, **options)
    assert calls == []
