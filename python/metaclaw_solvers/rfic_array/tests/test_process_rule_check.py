"""Software-only source/receipt/report boundaries; no native launch."""
from copy import deepcopy
from pathlib import Path
from xml.sax.saxutils import escape
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import process_rule_check as rules


def report(tmp_path,*,markers=True):
    path=tmp_path/'result.lyrdb'
    items=("<item><cell>TOP</cell><category>'TM2.a'</category><values><value>polygon: (0,0;0,1;1,1)</value></values></item>" if markers else '')
    path.write_text('<report-database><top-cell>TOP</top-cell><original-file>'+escape(str(tmp_path/'input.gds'))+
        '</original-file><categories><category><name>TM2.a</name><description>actual width rule</description><categories/></category>'+
        '</categories><cells><cell><name>TOP</name></cell></cells><items>'+items+'</items></report-database>',encoding='utf-8')
    return path


def test_zero_and_nonzero_markers_are_distinct_from_execution_status(tmp_path):
    path=report(tmp_path)
    result=rules.parse_report(path,top_cell='TOP',source_layout=tmp_path/'input.gds')
    assert result['violation_count']==1 and result['category_counts']=={'TM2.a':1}
    report(tmp_path,markers=False)
    assert rules.parse_report(path,top_cell='TOP',source_layout=tmp_path/'input.gds')['violation_count']==0


@pytest.mark.parametrize('defect',[None,'generator','input_log','output_log','missing_log','duplicate_log','unbound_empty_source'])
def test_native_empty_original_file_requires_actual_generator_and_exact_log_paths(tmp_path,defect):
    path=report(tmp_path,markers=False);deck=tmp_path/'deck/ihp-sg13g2.drc'
    encoded=str(deck.resolve()).replace('\\','\\\\').replace("'","\\'")
    text=path.read_text();start=text.index('<original-file>');end=text.index('</original-file>')+len('</original-file>')
    text=text[:start]+'<original-file/><generator>'+escape("drc: script='"+encoded+"'")+'</generator>'+text[end:]
    path.write_text(text)
    log='prefix : Starting running IHP-SG13G2 KLayout DRC runset on '+str(tmp_path/'input.gds')+'\n'
    log+='prefix : IHP-SG13G2 KLayout DRC runset output at: '+str(path)+'\n'
    if defect=='generator':path.write_text(text.replace('ihp-sg13g2.drc','wrong.drc'))
    elif defect=='input_log':log=log.replace('input.gds','wrong.gds')
    elif defect=='output_log':log=log.replace('result.lyrdb','other.lyrdb')
    elif defect=='missing_log':log=None
    elif defect=='duplicate_log':log+=log
    kwargs={} if defect=='unbound_empty_source' else {'expected_deck':deck,'native_log':log}
    if defect is None:
        result=rules.parse_report(path,top_cell='TOP',source_layout=tmp_path/'input.gds',**kwargs)
        assert result['violation_count']==0
        assert result['native_source_provenance']['original_file'] is None
        assert result['native_source_provenance']['original_file_status']=='NOT_REPORTED_BY_NATIVE'
    else:
        with pytest.raises(ValueError):rules.parse_report(path,top_cell='TOP',source_layout=tmp_path/'input.gds',**kwargs)


@pytest.mark.parametrize('defect',['top','input','unknown_category','unknown_cell','missing_items','entity','malformed'])
def test_malformed_or_wrong_scope_report_does_not_pass(tmp_path,defect):
    path=report(tmp_path);text=path.read_text()
    if defect=='top':text=text.replace('<top-cell>TOP','<top-cell>OTHER')
    elif defect=='input':text=text.replace('input.gds','wrong.gds')
    elif defect=='unknown_category':text=text.replace("<category>'TM2.a'","<category>'TV2.c'")
    elif defect=='unknown_cell':text=text.replace('<cell>TOP</cell>','<cell>OTHER</cell>')
    elif defect=='missing_items':text=text.replace('<items>','<wrong>').replace('</items>','</wrong>')
    elif defect=='entity':text='<!DOCTYPE x [<!ENTITY leak SYSTEM "file:///not-read">]>'+text
    else:text=text[:-30]
    path.write_text(text)
    with pytest.raises((ValueError,rules.ET.ParseError)):
        rules.parse_report(path,top_cell='TOP',source_layout=tmp_path/'input.gds')


def test_vendor_table_selection_is_explicit_and_never_full_signoff(tmp_path):
    opt=rules.options('access_beol',tmp_path,'TOP')
    assert opt['tables']=='metal1 metaln via1 vian topvia1 topmetal1 topvia2 topmetal2'
    assert all(opt[k]=='true' for k in ('no_feol','no_beol','no_pin','no_forbidden','no_offgrid','no_angle'))
    assert rules.options('main_core',tmp_path,'TOP')['no_feol']=='false'
    command=rules.command('C:/exact/klayout.exe',tmp_path,'TOP','topmetal2_topvia2')
    assert command[:3]==['C:/exact/klayout.exe','-b','-r']
    assert 'tables=topmetal2 topvia2' in command and all(x!='shell' for x in command)
    with pytest.raises(ValueError):rules.options('invented_full_signoff',tmp_path,'TOP')


def test_transitive_deck_closure_preserves_source_and_rejects_escape(tmp_path):
    (tmp_path/'rule_decks').mkdir()
    (tmp_path/'ihp-sg13g2.drc').write_text('# %include rule_decks/layers_def.drc\n')
    (tmp_path/'rule_decks/layers_def.drc').write_text('input(134, 0)\n')
    (tmp_path/'rule_decks/sg13g2_tech_default.json').write_text('{}')
    assert sorted(rules.closure(tmp_path))==['ihp-sg13g2.drc','rule_decks/layers_def.drc','rule_decks/sg13g2_tech_default.json']
    (tmp_path/'rule_decks/layers_def.drc').write_text('# %include ../../outside.drc\n')
    with pytest.raises(ValueError,match='escapes'):rules.closure(tmp_path)


def stopped(command,job,operation,subject):
    return {'status':'PROCESS_COMPLETED','command':command,'exit_code':0,
        'execution_policy':{'deadline':{'mode':'unbounded'}},
        'ledger_receipt':{'family':'static_device_extraction','status':'process_completed','worker_completion_status':'stopped',
            'resources':{'operation':operation,'subject':subject,'job_dir':str(job),
                'command':command,'requested_memory_bytes':rules.MEMORY}},
        'process_tree':{'scope':'windows_job_including_descendants','active_processes':0,'terminated_by_limit':0,'root_exit_code':0}}


@pytest.mark.parametrize('defect',['unknown','live_child','exit','wrong_command','finite_timer','bool_exit'])
def test_worker_lifecycle_is_required_before_rule_interpretation(tmp_path,defect):
    argv=['synthetic.exe'];value=stopped(argv,tmp_path,'fixture_process_check','process_fixture')
    if defect=='unknown':value['ledger_receipt']['worker_completion_status']='unknown'
    elif defect=='live_child':value['process_tree']['active_processes']=1
    elif defect=='exit':value['exit_code']=1
    elif defect=='wrong_command':value['command']=['other.exe']
    elif defect=='finite_timer':value['execution_policy']['deadline']={'mode':'finite','seconds':120}
    else:value['exit_code']=False
    with pytest.raises(ValueError):rules._completed(value,argv,tmp_path,'fixture_process_check','process_fixture')


def test_both_native_processes_use_original_campaign_and_completion_policy(tmp_path,monkeypatch):
    ledger=object();calls=[];plan={'id':'synthetic','job_dir':str(tmp_path),'scope':'process_fixture',
        'profile':{'executable':'C:/synthetic-never-executed.exe'},'command':['C:/synthetic-never-executed.exe','-b','-r','captured.drc'],
        'expected_engine_version':'KLayout 0.30.5'}
    monkeypatch.setattr(rules,'validate',lambda p:tmp_path)
    monkeypatch.setattr(rules.engineering_campaign,'resolve_execution',lambda *a:{'deadline':{'mode':'unbounded'}})
    def fake_run(actual,**kw):
        assert actual is ledger
        assert kw['timeout_seconds'] is None and kw['memory_bytes']==2*1024**3
        calls.append(kw);job=Path(kw['job_dir']);job.mkdir(exist_ok=True)
        yaml_io.write_yaml(job/'execution.yaml',stopped(kw['command'],job,kw['operation'],kw['subject']))
        (job/'stdout.log').write_text('KLayout 0.30.5\n')
    monkeypatch.setattr(rules.engineering_campaign,'run_command',fake_run)
    monkeypatch.setattr(rules,'collect',lambda p:{'schema':rules.RESULT,'physical_qualified':False})
    rules.run(plan,ledger=ledger,authority_ref='SYNTHETIC_NO_AUTHORITY')
    assert [c['operation'] for c in calls]==['native_tool_probe','fixture_process_check']
    assert all(c['family']=='static_device_extraction' for c in calls)


def test_wrong_observed_version_prevents_rule_launch(tmp_path,monkeypatch):
    plan={'id':'synthetic','scope':'process_fixture','profile':{'executable':'synthetic'},'expected_engine_version':'KLayout 0.30.5'}
    calls=[];monkeypatch.setattr(rules,'validate',lambda p:tmp_path)
    monkeypatch.setattr(rules.engineering_campaign,'resolve_execution',lambda *a:{'deadline':{'mode':'unbounded'}})
    def fake_run(ledger,**kw):
        calls.append(kw);job=kw['job_dir'];job.mkdir()
        yaml_io.write_yaml(job/'execution.yaml',stopped(kw['command'],job,kw['operation'],kw['subject']))
        (job/'stdout.log').write_text('KLayout 0.29.0\n')
    monkeypatch.setattr(rules.engineering_campaign,'run_command',fake_run)
    with pytest.raises(ValueError,match='version mismatch'):rules.run(plan,ledger=object(),authority_ref='SYNTHETIC')
    assert len(calls)==1


def test_actual_rule_fixtures_are_source_bound_before_native_results(tmp_path):
    pya=pytest.importorskip('pya')
    repo=Path(__file__).resolve().parents[4]
    pdk=repo/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    if not pdk.exists():pytest.skip('Retained official PDK required')
    rows=rules.prepare_fixtures(pdk,tmp_path/'fixtures')
    assert [r['expectation']['required_violating_category'] for r in rows]==[None,'TM2.a','TV2.c']
    assert all(r['expectation']['defined_before_native_observation'] is True for r in rows)
    for row in rows:
        layout=pya.Layout();layout.read(str(Path(row['folder'])/'layout.gds'))
        assert layout.cell('PROCESS_RULE_FIXTURE') is not None
        assert row['expectation']['source_layers']['topvia2_drw']==[133,0]
        assert row['expectation']['source_rules_um']['TM2_a']=='2.0'
    value={'schema':rules.RESULT,'rule_set':'topmetal2_topvia2','execution_status':'PROCESS_COMPLETED',
        'violation_count':1,'category_counts':{'TM2.a':1},'rule_status':'VIOLATIONS'}
    assert rules.assess_fixture(rows[1]['expectation'],value)['assertion']=='PASS'
    assert rules.assess_fixture(rows[0]['expectation'],value)['assertion']=='FAIL'
    assert rules.assess_fixture(rows[2]['expectation'],value)['assertion']=='FAIL'
