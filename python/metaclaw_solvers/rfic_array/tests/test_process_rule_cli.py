"""Actual CLI admission/collection wiring; execution is replaced only in unit cases."""
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import __main__ as cli,process_rule_check


def prepared(tmp_path):
    folder=tmp_path/'prepared';folder.mkdir()
    yaml_io.write_yaml(folder/'process-rule-plan.yaml',{'job_dir':str(folder)})
    return folder


@pytest.mark.parametrize('verdict,count,code',[
    ('NO_VIOLATIONS_IN_SELECTED_SCOPE',0,0),('VIOLATIONS',1,2)])
def test_collect_is_readonly_and_preserves_prior_output(tmp_path,monkeypatch,verdict,count,code):
    folder=prepared(tmp_path);output=tmp_path/'readback.yaml';seen=[]
    result={'rule_status':verdict,'violation_count':count,'physical_qualified':False}
    monkeypatch.setattr(process_rule_check,'run',lambda *a,**k:pytest.fail('Collection must not dispatch'))
    def collect(plan):seen.append(plan);return result
    monkeypatch.setattr(process_rule_check,'collect',collect)
    args=['process-rule-collect','--run-dir',str(folder),'--output',str(output)]
    assert cli.main(args)==code and yaml_io.read_yaml(output)==result
    original=output.read_bytes()
    assert cli.main(args)==1 and len(seen)==1 and output.read_bytes()==original


@pytest.mark.parametrize('fault',['no_ledger','empty_ledger','no_authority','moved_plan','output_on_run','authority_on_collect'])
def test_invalid_dispatch_or_collection_never_opens_a_ledger(tmp_path,monkeypatch,fault):
    folder=prepared(tmp_path);ledger=tmp_path/'ledger';ledger.mkdir()
    if fault!='empty_ledger':(ledger/'ado.sqlite3').write_text('unit sentinel; never opened')
    args=['process-rule-run','--run-dir',str(folder),'--campaign-root',str(ledger),'--authority-ref','existing_authority']
    if fault=='no_ledger':args=args[:3]+args[5:]
    if fault=='no_authority':args=args[:-2]
    if fault=='moved_plan':yaml_io.write_yaml(folder/'process-rule-plan.yaml',{'job_dir':str(tmp_path/'elsewhere')},overwrite=True)
    if fault=='output_on_run':args+=['--output',str(tmp_path/'out.yaml')]
    if fault=='authority_on_collect':args=['process-rule-collect','--run-dir',str(folder),'--output',str(tmp_path/'out.yaml'),'--authority-ref','existing_authority']
    monkeypatch.setattr(cli,'_ledger',lambda *a:pytest.fail('Invalid request must not open ledger'))
    monkeypatch.setattr(process_rule_check,'run',lambda *a,**k:pytest.fail('Invalid request must not dispatch'))
    monkeypatch.setattr(process_rule_check,'collect',lambda *a:pytest.fail('Invalid request must not collect'))
    assert cli.main(args)==1


def test_run_passes_existing_ledger_and_explicit_authority_to_production(tmp_path,monkeypatch):
    folder=prepared(tmp_path);ledger=tmp_path/'ledger';ledger.mkdir()
    (ledger/'ado.sqlite3').write_text('unit sentinel; opened by substituted boundary only')
    marker=object();seen=[]
    def open_ledger(path):assert path==ledger;return marker
    def run(plan,**kwargs):
        assert kwargs=={'ledger':marker,'authority_ref':'retained_authority'}
        seen.append(plan)
        return {'rule_status':'VIOLATIONS','violation_count':2,'physical_qualified':False}
    monkeypatch.setattr(cli,'_ledger',open_ledger)
    monkeypatch.setattr(process_rule_check,'run',run)
    assert cli.main(['process-rule-run','--run-dir',str(folder),'--campaign-root',str(ledger),
        '--authority-ref','retained_authority'])==2
    assert seen==[{'job_dir':str(folder)}]
