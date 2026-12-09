"""Original operator records are readonly; no actual journal/config/process access."""
import importlib.util
import json
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location("hfss_operator_supersession",ROOT/"scripts/hfss_operator_supersession.py")
tool=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(tool)


def records(tmp_path):
    auth=tmp_path/'authorization.json';review=tmp_path/'review.json';terminal=tmp_path/'terminal.json'
    a=dict(schema=tool.AUTH_SCHEMA,action=tool.ACTION,transaction_id=tool.TARGET,
        basis='delegated_maintenance_under_current_user_request',independent_human_xml_review=False,
        restored=False,launch_permitted_this_invocation=False)
    r=dict(schema='metaclaw.hfss-operator-supersession-review/1',transaction_id=tool.TARGET,
        authorization_path=str(auth),approved=True)
    t=dict(schema='metamaxwell.host-global-hfss-active-config-terminal/v1',transaction_id=tool.TARGET,
        status='operator_superseded_abandoned',accepted_host_state=True,restored=False,user_config_mutated=False,
        launch_permitted_this_invocation=False,authorization=a,independent_tool_review=r)
    for p,v in ((auth,a),(review,r),(terminal,t)):p.write_text(json.dumps(v))
    return auth,review,terminal


def test_original_history_verifies_without_mutation(tmp_path):
    paths=records(tmp_path);before={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in paths}
    value=tool.verify_retained(*paths)
    assert value['status']=='verified_historical_record'
    assert value['launch_permitted_this_invocation'] is False
    assert before=={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in paths}


@pytest.mark.parametrize('damage',['scope','review','terminal','binding','duplicate'])
def test_history_rejects_false_scope_or_links(tmp_path,damage):
    a,r,t=records(tmp_path)
    if damage=='duplicate':a.write_text('{"schema":1,"schema":2}')
    else:
        p=r if damage=='review' else t if damage in ('terminal','binding') else a
        value=json.loads(p.read_text())
        if damage=='scope':value['transaction_id']='another'
        elif damage=='review':value['approved']=False
        elif damage=='terminal':value['restored']=True
        else:value['authorization']['basis']='invented'
        p.write_text(json.dumps(value))
    with pytest.raises(ValueError):tool.verify_retained(a,r,t)


@pytest.mark.parametrize('action',[tool.prepare,tool.apply])
def test_original_approval_cannot_start_new_maintenance(action):
    with pytest.raises(ValueError,match='read-only'):action()


def test_relative_evidence_refused():
    with pytest.raises(ValueError,match='absolute'):tool.read_original(Path('relative.json'))
