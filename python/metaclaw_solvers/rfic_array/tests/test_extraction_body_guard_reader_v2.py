"""Synthetic file/lifetime/typed-stage boundaries; no native process launches."""
from copy import deepcopy
import json
from types import SimpleNamespace as Obj
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import phase_driver_parent as parent


@pytest.fixture
def subject():
    from metaclaw_solvers.rfic_array import extraction_body_fixtures
    return extraction_body_fixtures


MAPPING="\n".join(["migrated = circuit.create_device(target_class, device.name)",
    '%w[D G S B].each do |term_name|','migrated.connect_terminal(target_term_id, net) unless net.nil?',
    '%w[L W AS AD PS PD].each do |param_name|','migrated.set_parameter(param_name, device.parameter(source_param_id))',
    "migrated.set_parameter('rfmode', 1)","apply_rfmos_model_mapping.call(netlist, 'layout_netlist')"])
GLOBALS="'rfnmos' => 'sg13_lv_nmos',"


def stage_records(subject,negative=False):
    expected=subject.oracle('rfnmos_ng2_w10',negative=negative)
    nets=[{'id':n,'name':name,'circuit_id':'c0'} for n,name in
        [('d','D'),('g','G'),('s','S'),('body','BODY'),('float','')]]
    params=[{'name':k,'value':v,'unit':u} for k,v,u in [('L',.13,'um'),('W',5.,'um'),
        ('AS',1.75,'um^2'),('AD',.975,'um^2'),('PS',10.7,'um'),('PD',5.39,'um')]]
    raw={'top_cell':'channel_device_fixture','dbu_um':.001,'circuits':[{'id':'c0','name':'channel_device_fixture'}],
        'nets':nets,'devices':[{'id':f'd{i}','name':f'${i}','family':'rfnmos','parameters':deepcopy(params),
            'terminals':[{'role':r,'net_id':n} for r,n in [('D','d'),('G','g'),('S','s'),('B','float' if negative else 'body')]],
            'raw_locator':{'circuit_name':'channel_device_fixture'}} for i in range(2)]}
    saved=deepcopy(raw);saved['circuits'][0]['id']='saved.c0'
    for n in saved['nets']:n['id']='saved.'+n['id'];n['circuit_id']='saved.c0'
    for d in saved['devices']:
        d['id']='saved.'+d['id'];d['family']='sg13_lv_nmos'
        d['parameters'].append({'name':'rfmode','value':1.,'unit':'unknown'})
        for t in d['terminals']:t['net_id']='saved.'+t['net_id']
    return expected,raw,saved


@pytest.mark.parametrize('negative',[False,True])
def test_saved_view_is_explicit_without_rewriting_original_stage(subject,negative):
    expected,raw,saved=stage_records(subject,negative);before=(deepcopy(raw),deepcopy(saved))
    projected,report=subject._finite_saved_stage(expected,raw,saved,mapping_text=MAPPING,globals_text=GLOBALS)
    assert (raw,saved)==before
    assert all(d['family']=='rfnmos' and len(d['parameters'])==6 for d in projected['devices'])
    assert report['strict_replay_promoted'] is False and report['terminal_support_equivalence_established'] is False


@pytest.mark.parametrize('defect',['mode0','mode_missing','mode_bool','mode_unit','family','extra_parameter',
    'parameter','unit','count','body_partition','gate_short','unreferenced_net','mapping','globals'])
def test_saved_fixture_mapping_is_not_a_global_alias(subject,defect):
    expected,raw,saved=stage_records(subject)
    subject._finite_saved_stage(expected,raw,saved,mapping_text=MAPPING,globals_text=GLOBALS)
    d=saved['devices'][0];mapping=MAPPING;globals_text=GLOBALS
    if defect=='mode0':d['parameters'][-1]['value']=0
    elif defect=='mode_missing':d['parameters'].pop()
    elif defect=='mode_bool':d['parameters'][-1]['value']=True
    elif defect=='mode_unit':d['parameters'][-1]['unit']='1'
    elif defect=='family':d['family']='rfnmos'
    elif defect=='extra_parameter':d['parameters'].append({'name':'invented','value':1,'unit':'1'})
    elif defect=='parameter':d['parameters'][2]['value']+=.001
    elif defect=='unit':d['parameters'][0]['unit']='m'
    elif defect=='count':saved['devices'].pop()
    elif defect=='body_partition':d['terminals'][-1]['net_id']='saved.g'
    elif defect=='gate_short':d['terminals'][1]['net_id']='saved.s'
    elif defect=='unreferenced_net':saved['nets'].append({'id':'new','name':'','circuit_id':'saved.c0'})
    elif defect=='mapping':mapping=mapping.replace("'rfmode', 1","'rfmode', 0")
    else:globals_text="'rfnmos' => 'sg13_hv_nmos',"
    with pytest.raises(ValueError):subject._finite_saved_stage(expected,raw,saved,mapping_text=mapping,globals_text=globals_text)


def receipt_fixture(root):
    from metaclaw_solvers.rfic_array import extraction_database as ed
    req={k:'synthetic_'+k for k in ed.IDENTITY};req['source_binding']={'project_id':'synthetic'}
    plan={'command':['synthetic-native','-b']}
    receipt={**deepcopy(req),'producer':'klayout_official_ihp','status':'COLLECTED','exit_code':0,
        'process_release':'owned context closed','command':plan['command'],
        'memory':{'scope':'windows_job_committed_memory_including_descendants'},
        'process_tree':{'scope':'windows_job_including_descendants','active_processes':0,'terminated_by_limit':0,'root_exit_code':0},
        'ledger_receipt':{'family':'static_device_extraction','status':'process_completed','worker_completion_status':'stopped',
            'resources':{'subject':'process_fixture','operation':'static_device_extraction','job_dir':str(root),'command':plan['command']}}}
    return req,plan,receipt


@pytest.mark.parametrize('defect',['running','unknown_stop','active_child','wrong_subject','wrong_job','exit_bool','binding'])
def test_receipt_requires_historical_fixture_stopped_ownership(subject,tmp_path,defect):
    req,plan,r=receipt_fixture(tmp_path)
    subject._finite_receipt(r,req,plan,tmp_path)
    if defect=='running':r['status']='RUNNING'
    elif defect=='unknown_stop':r['ledger_receipt']['worker_completion_status']='unknown'
    elif defect=='active_child':r['process_tree']['active_processes']=1
    elif defect=='wrong_subject':r['ledger_receipt']['resources']['subject']='ch_00'
    elif defect=='wrong_job':r['ledger_receipt']['resources']['job_dir']='other'
    elif defect=='exit_bool':r['exit_code']=False
    else:r['source_binding']={}
    with pytest.raises(ValueError,match='stopped'):subject._finite_receipt(r,req,plan,tmp_path)


@pytest.fixture
def boundary(tmp_path,monkeypatch,subject):
    folder=tmp_path/'fixture';folder.mkdir();job=tmp_path/'native';job.mkdir();pdk=tmp_path/'pdk'
    for name in ('libs.tech/klayout/python/sg13g2_pycell_lib','libs.tech/klayout/tech/lvs/rule_decks'):
        (pdk/name).mkdir(parents=True);(pdk/name/'source.txt').write_text('original source')
    executable=tmp_path/'native.exe';executable.write_bytes(b'not executable: synthetic test')
    (folder/'fixture.json').write_text(json.dumps({'pdk_root':str(pdk)}))
    (folder/'reference.cdl').write_text('original circuit')
    (job/'result.yaml').write_text('original native result')
    yaml_io.write_yaml(job/'extraction-plan.yaml',{'profile':{'executable':str(executable)}})
    # Mock the old native/profile capture admission only; real bounded input
    # witness, public orchestration, publication and all mutation gates run.
    monkeypatch.setattr(parent._InspectionInputs,'native',lambda self,root:self.tree(root))
    seen=[]
    def read(root,source,witness,check):
        check();seen.append((root,source,tuple(witness.files)))
        return {'assertion':'synthetic supplied boundary only','solver_dispatched':False}
    monkeypatch.setattr(subject,'_finite_guard_read_current',read)
    return Obj(subject=subject,folder=folder,job=job,pdk=pdk,out=tmp_path/'fresh',seen=seen,read=read)


def test_path_owned_capture_publish_and_fresh_destination(boundary):
    b=boundary;out=b.subject.inspect_finite_guard(b.job,b.folder/'fixture.json',destination=b.out)
    assert len(b.seen)==1 and json.loads((b.out/'report.json').read_text())==out
    assert (b.job/'result.yaml').read_text()=='original native result'
    with pytest.raises(FileExistsError):b.subject.inspect_finite_guard(b.job,b.folder/'fixture.json',destination=b.out)
    assert len(b.seen)==1


@pytest.mark.parametrize('defect',['native','source','membership','cancel'])
def test_changed_or_cancelled_inputs_cannot_publish(boundary,monkeypatch,defect):
    b=boundary;cancel=[False]
    def read(*args):
        result=b.read(*args)
        if defect=='native':(b.job/'result.yaml').write_text('mutated! native result')
        elif defect=='source':(b.folder/'reference.cdl').write_text('modified circuit')
        elif defect=='membership':(b.folder/'added.txt').write_text('extra')
        else:cancel[0]=True
        return result
    monkeypatch.setattr(b.subject,'_finite_guard_read_current',read)
    with pytest.raises((ValueError,InterruptedError)):
        b.subject.inspect_finite_guard(b.job,b.folder/'fixture.json',destination=b.out,cancelled=lambda:cancel[0])
    assert not b.out.exists()


def test_report_output_cannot_modify_original_job(boundary):
    b=boundary
    with pytest.raises(ValueError,match='overlap'):
        b.subject.inspect_finite_guard(b.job,b.folder/'fixture.json',destination=b.job/'new-report')
    assert b.seen==[] and not (b.job/'new-report').exists()


def test_post_write_input_change_retains_failed_publication(boundary,monkeypatch):
    b=boundary;original=parent._InspectionInputs.current
    def current(self):
        if (b.out/'report.json').exists():(b.folder/'reference.cdl').write_text('modified circuit')
        original(self)
    monkeypatch.setattr(parent._InspectionInputs,'current',current)
    with pytest.raises(ValueError):b.subject.inspect_finite_guard(b.job,b.folder/'fixture.json',destination=b.out)
    assert (b.out/'report.json').is_file() and (b.out/'publication-failed.txt').is_file()


@pytest.mark.parametrize('defect',['pyc','pyo','cache_directory','late_report'])
def test_exact_publication_roster_and_late_output_bytes_remain_owned(boundary,monkeypatch,defect):
    b=boundary
    # Passing independent output first; the negative uses a fresh destination.
    good=b.out.with_name('passing-output')
    assert b.subject.inspect_finite_guard(b.job,b.folder/'fixture.json',destination=good)['solver_dispatched'] is False
    original=parent._InspectionInputs.current;injected=[]
    def current(self):
        original(self)
        target=b.out/'report.json'
        if target.exists() and target.resolve() in self.files and not injected:
            injected.append(defect)
            if defect=='cache_directory':(b.out/'__pycache__').mkdir()
            elif defect=='late_report':
                old=target.read_bytes();target.write_bytes(old.replace(b'synthetic',b'changed!!',1))
            else:(b.out/('unwanted.'+defect)).write_bytes(b'ignored by input witness, forbidden in output')
    monkeypatch.setattr(parent._InspectionInputs,'current',current)
    with pytest.raises(ValueError):b.subject.inspect_finite_guard(b.job,b.folder/'fixture.json',destination=b.out)
    assert injected==[defect] and (b.out/'publication-failed.txt').is_file()


def test_captured_record_is_not_replaced_by_a_second_live_read(boundary,monkeypatch):
    b=boundary
    def read(root,folder,witness,check):
        captured=witness.read(folder/'fixture.json')
        assert captured=={'pdk_root':str(b.pdk)}
        assert witness.files[folder/'reference.cdl']==b'original circuit'
        check();return {'captured_fixture':captured,'solver_dispatched':False}
    monkeypatch.setattr(b.subject,'_finite_guard_read_current',read)
    assert b.subject.inspect_finite_guard(b.job,b.folder/'fixture.json',destination=b.out)['captured_fixture']['pdk_root']==str(b.pdk)


@pytest.mark.parametrize('defect',[None,'geometry','text','metadata','reference'])
def test_exact_source_regeneration_reopens_original_full_fixture(subject,tmp_path,monkeypatch,defect):
    pya=pytest.importorskip('pya');expected=subject.oracle('rfnmos_ng2_w10')
    layout=pya.Layout();layout.dbu=.005;cell=layout.create_cell(expected['base_device_oracle']['top_cell'])
    cell.shapes(layout.layer(8,0)).insert(pya.Box(0,0,100,100))
    cell.shapes(layout.layer(8,25)).insert(pya.Text('BODY',pya.Trans(10,10)))
    layout.write(str(tmp_path/'layout.gds'))
    metadata={'contact_selection':{'synthetic_exact_source':'retained'}}
    monkeypatch.setattr(subject,'_generate',lambda *a:(layout,cell,deepcopy(metadata)))
    record={'fixture_id':expected['fixture_id'],'fixture_revision':subject.REVISION,
        'top_cell':cell.name,'dbu_um':.005,'required_families':['rfnmos'],'status':'PREPARED_NOT_EXECUTED',
        'physical_qualified':False,'pdk_root':'synthetic PCell boundary','metadata':deepcopy(metadata)}
    reference=subject.base._reference(expected['base_device_oracle']).encode('ascii')
    assert subject._finite_fixture_source(record,expected,tmp_path,reference=reference,layout_bytes=(tmp_path/'layout.gds').read_bytes())==metadata['contact_selection']
    if defect is None:return
    if defect in ('geometry','text'):
        modified=pya.Layout();modified.read(str(tmp_path/'layout.gds'));top=modified.top_cell()
        if defect=='geometry':top.shapes(modified.layer(8,0)).insert(pya.Box(200,0,300,100))
        else:top.shapes(modified.layer(8,25)).insert(pya.Text('changed',pya.Trans()))
        modified.write(str(tmp_path/'layout.gds'))
    elif defect=='metadata':record['metadata']['contact_selection']['synthetic_exact_source']='modified'
    else:reference+=b'* changed intent\n'
    with pytest.raises(ValueError):subject._finite_fixture_source(record,expected,tmp_path,reference=reference,layout_bytes=(tmp_path/'layout.gds').read_bytes())


@pytest.fixture
def read_boundary(subject,tmp_path,monkeypatch):
    pya=pytest.importorskip('pya')
    from metaclaw_solvers.rfic_array import extraction_database as ed,extraction_backend,extraction_request,extraction_results
    from metaclaw_core.rfdesign import extraction_evidence
    folder=tmp_path/'fixture';folder.mkdir();root=tmp_path/'job';root.mkdir()
    expected,raw,saved=stage_records(subject)
    req,plan,receipt=receipt_fixture(root)
    req.update(top_cell=raw['top_cell'],dbu_um=.001,profile_id='profile',
        inputs={'layout':{'source_path':str(folder/'layout.gds')},'intended':{'source_path':str(folder/'reference.cdl')}})
    plan.update(job_dir=str(root),request=deepcopy(req),profile={'profile_id':'profile','families':{},
        'source_root':str(tmp_path/'pdk/libs.tech/klayout/tech/lvs')})
    for k in (*ed.IDENTITY,'source_binding'):receipt[k]=deepcopy(req[k])
    record={'pdk_root':str(tmp_path/'pdk'),'dbu_um':.005}
    result={'recognition':{'status':'complete'},'execution':{'status':'completed','exit_code':0,'producer':'klayout_official_ihp'},
        'comparison':{'status':'not_requested'}}
    for path,value in [(folder/'fixture.json',record),(folder/'oracle.json',expected),
        (root/'request.yaml',req),(root/'extraction-plan.yaml',plan),(root/'execution.yaml',receipt),(root/'result.yaml',result)]:
        if path.suffix=='.json':path.write_text(json.dumps(value))
        else:yaml_io.write_yaml(path,value)
    (folder/'reference.cdl').write_bytes(b'captured original reference')
    (folder/'layout.gds').write_bytes(b'synthetic captured GDS parser boundary')
    native=root/'native';(native/'deck/rule_decks').mkdir(parents=True)
    (native/'raw-extraction.json').write_text(json.dumps(raw))
    (native/'result.l2n').write_bytes(b'#%l2n-klayout\nsynthetic lower-native boundary, not evidence')
    (native/'deck/rule_decks/rfmos_model_mapping.lvs').write_text(MAPPING)
    (native/'deck/rule_decks/globals.lvs').write_text(GLOBALS)
    w=parent._InspectionInputs();w.tree(folder);w.tree(root);calls=[]
    monkeypatch.setattr(subject,'_finite_fixture_source',lambda *a,**k:calls.append('source') or {'exact':'selection'})
    monkeypatch.setattr(extraction_request,'validate_staged',lambda *a:calls.append('staged'))
    monkeypatch.setattr(extraction_evidence,'inspect_result',lambda *a,**k:calls.append('imported'))
    monkeypatch.setattr(subject,'evaluate_imported_result',lambda *a,**k:calls.append('raw_oracle') or {'assertion':'PASS'})
    monkeypatch.setattr(extraction_backend,'collect',lambda *a,**k:calls.append('collect') or {'raw_result':deepcopy(raw),'raw_artifacts':[]})
    monkeypatch.setattr(extraction_results,'normalize',lambda *a,**k:calls.append('normalize') or deepcopy(result))
    monkeypatch.setattr(pya,'LayoutToNetlist',lambda:Obj(read_l2n=lambda path:calls.append('saved_read')))
    monkeypatch.setattr(ed,'source_layer_bindings',lambda *a:{})
    monkeypatch.setattr(ed,'connection_rule_locators',lambda *a:[])
    monkeypatch.setattr(ed,'compare',lambda *a:{'inventory_relation':'NOT_ESTABLISHED'})
    monkeypatch.setattr(subject,'observe_finite_guard',lambda *a,**k:calls.append('finite_query') or {'saved_inventory':deepcopy(saved)})
    monkeypatch.setattr(subject,'evaluate_finite_observation',lambda *a,**k:calls.append('finite_assessment') or {'assertion':'PASS'})
    return Obj(root=root,folder=folder,w=w,calls=calls,subject=subject,req=req,plan=plan,receipt=receipt,result=result,raw=raw)


def test_existing_admission_and_new_saved_reader_all_run_in_one_capture(read_boundary):
    b=read_boundary;report=b.subject._finite_guard_read_current(b.root,b.folder,b.w,b.w.current)
    assert b.calls==['source','staged','imported','raw_oracle','collect','normalize','saved_read','finite_query','finite_assessment']
    assert report['strict_raw_saved_replay']=={'inventory_relation':'NOT_ESTABLISHED'}
    assert report['saved_stage_relation']['strict_replay_promoted'] is False
    assert all(report[k] is False for k in ('body_access_qualified','physical_qualified','rf_qualified','solver_dispatched','historical_evidence_modified'))


@pytest.mark.parametrize('defect',['layout_source','profile','plan_request','receipt','imported_reanalysis','raw_collect','lvs_database'])
def test_path_reader_refuses_binding_or_evidence_mismatch_before_saved_queries(read_boundary,monkeypatch,defect):
    b=read_boundary
    from metaclaw_solvers.rfic_array import extraction_backend,extraction_results
    if defect=='layout_source':b.req['inputs']['layout']['source_path']=str(b.folder/'other.gds')
    elif defect=='profile':b.plan['profile']['profile_id']='other'
    elif defect=='plan_request':b.plan['request']['request_id']='other'
    elif defect=='receipt':b.receipt['process_tree']['active_processes']=1
    elif defect=='imported_reanalysis':monkeypatch.setattr(extraction_results,'normalize',lambda *a,**k:{'mutated':True})
    elif defect=='raw_collect':monkeypatch.setattr(extraction_backend,'collect',lambda *a,**k:{'raw_result':{},'raw_artifacts':[]})
    else:
        (b.root/'native/result.l2n').write_bytes(b'#%lvs-klayout\nwrong database kind')
        b.w=parent._InspectionInputs();b.w.tree(b.folder);b.w.tree(b.root)
    if defect in ('layout_source','profile','plan_request','receipt'):
        for path,value in [(b.root/'request.yaml',b.req),(b.root/'extraction-plan.yaml',b.plan),(b.root/'execution.yaml',b.receipt)]:
            yaml_io.write_yaml(path,value,overwrite=True)
        b.w=parent._InspectionInputs();b.w.tree(b.folder);b.w.tree(b.root)
    with pytest.raises(ValueError):b.subject._finite_guard_read_current(b.root,b.folder,b.w,b.w.current)
    assert 'saved_read' not in b.calls


def test_source_parser_uses_captured_gds_during_temporary_valid_replacement(subject,tmp_path,monkeypatch):
    """Synthetic source bytes, not a native readback or PCell qualification."""
    pya=pytest.importorskip('pya');expected=subject.oracle('rfnmos_ng2_w10')
    layout=pya.Layout();layout.dbu=.005;cell=layout.create_cell(expected['base_device_oracle']['top_cell'])
    cell.shapes(layout.layer(8,0)).insert(pya.Box(0,0,100,100))
    path=tmp_path/'layout.gds';layout.write(str(path));valid=path.read_bytes()
    metadata={'contact_selection':{'synthetic_exact_source':'retained'}}
    record={'fixture_id':expected['fixture_id'],'fixture_revision':subject.REVISION,
        'top_cell':cell.name,'dbu_um':.005,'required_families':['rfnmos'],'status':'PREPARED_NOT_EXECUTED',
        'physical_qualified':False,'pdk_root':'synthetic PCell boundary','metadata':deepcopy(metadata)}
    reference=subject.base._reference(expected['base_device_oracle']).encode('ascii')
    monkeypatch.setattr(subject,'_generate',lambda *a:(layout,cell,deepcopy(metadata)))
    assert subject._finite_fixture_source(record,expected,tmp_path,reference=reference,layout_bytes=valid)==metadata['contact_selection']
    bad=pya.Layout();bad.read_bytes(valid);bad.top_cell().shapes(bad.layer(8,0)).insert(pya.Box(200,0,300,100))
    bad.write(str(path));captured=path.read_bytes();assert captured!=valid
    touched=[]
    def temporary_valid(*args):
        path.write_bytes(valid);touched.append('valid live replacement')
        return layout,cell,deepcopy(metadata)
    monkeypatch.setattr(subject,'_generate',temporary_valid)
    try:
        with pytest.raises(ValueError,match='masks/pins/selection'):
            subject._finite_fixture_source(record,expected,tmp_path,reference=reference,layout_bytes=captured)
    finally:path.write_bytes(captured)
    assert touched==['valid live replacement'] and path.read_bytes()==captured
