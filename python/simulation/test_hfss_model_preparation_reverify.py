"""No-launch saved-model continuation, provenance and fresh-readback failures."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_reverify as continuation
from simulation.adapters.hfss_construction import model_preparation_geometry as geometry
from simulation.adapters.hfss_construction import model_preparation_em as em
from simulation.adapters.hfss_construction import model_preparation as transaction
from simulation.adapters.hfss_construction import units
from simulation.adapters.hfss_construction import model_preparation_draft_metadata as metadata


class Project:
    def __init__(self,path):self.path=Path(path);self.closed=False
    def GetName(self):
        assert not self.closed
        return self.path.stem
    def GetPath(self):
        assert not self.closed
        return str(self.path.parent)
    def __Invoke__(self,*args):raise AssertionError("No real native API in fake tests")


Project.__Invoke__._metaclaw_prepare_only=True


class Desktop:
    aedt_process_id=9000
    port=50052
    def __init__(self,events):self.odesktop=self;self.projects={};self.events=events;self.fault=None
    def GetProjectList(self):return list(self.projects)
    def CloseProject(self,name):
        self.events.append(("close",name))
        if self.fault=="close":return
        self.projects.pop(name).closed=True
    def OpenProject(self,path):
        self.events.append(("open",str(path)))
        if self.fault=="open":return None
        project=Project(path);self.projects[project.GetName()]=project
        return project


class App:
    def __init__(self,desktop,project,events):
        self.desktop_class=desktop;self.oproject=project;self.events=events
        self.odesign=SimpleNamespace(GetName=lambda:"Model")
    def save_project(self,path):
        self.events.append(("save",str(path)))
        if self.desktop_class.fault=="save":return False
        target=Path(path)
        assert not target.exists()
        target.write_bytes(b"NEW_SAVED_NATIVE_FAKE_ONLY")
        old=self.oproject.GetName();self.desktop_class.projects.pop(old)
        self.oproject.path=target;self.desktop_class.projects[self.oproject.GetName()]=self.oproject
        return True


@pytest.fixture
def harness(monkeypatch):
    root=Path(__file__).parents[2]/"tmp";root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hfss-reverify-",dir=root) as folder:
        root=Path(folder);parent=root/"parent";child=root/"child"
        original=parent/"outputs/001/model.aedt";payload=child/"runtime/continuation/CASE/source.aedt"
        working=child/"outputs/001/reverify-source.aedt";target=working.parent/"model.aedt";delivery=root/"retained/model.aedt"
        for path in (original,payload,working):path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b"SAVED_NATIVE_SOURCE_FAKE_ONLY")
        canonical={"model_id":"CASE","readiness":{"native_created":False,"native_reopen_verified":False,
            "setup_ready":False,"material_ready":False,"solve_ready":False,"solve_blockers":["TPU_RF_pending","contacts_pending"]}}
        trace={"boundary":"PyAEDT1.0.1.AedtObjWrapper.__Invoke__","native_method_counts":{"Import":1,"SaveAs":1,"OpenProject":1,"CloseProject":1},
               "analyze_calls":0,"blocked_analysis_attempts":[]}
        receipt={"schema":continuation.SCHEMA,"case_id":"CASE","accepted":False,"status":"preparation_failed",
            "stage":"independent_reopened_readback","native_created":True,"native_saved":True,"native_reopened":True,
            "project_path":str(original),"qualified":False,"authorizations":deepcopy(continuation.AUTHORIZATIONS),
            "solved":False,"converged":False,"scientifically_validated":False,"analyze_calls":0,"native_call_trace":deepcopy(trace),
            "construction_geometry":{"asset_mapping":{"assets":[]}},
            "construction_em":{"native_created":True,"region":{"name":"PreparationAir"},"basis_phase_calibration_pending":False,
                "native_physical_output_definitions":{"sampling_objects":[{"name":"PrepSampleRotor1"}]}},"unsupported_features":[]}
        case={"model_id":"CASE","canonical_path":"canonical/CASE.json","project_path":"outputs/001/model.aedt"}
        config={"schema":"metaclaw.hfss_model_preparation_snapshot/1","solve_requested":False,"analyze_calls_required":0,
                "analyze_calls_allowed":0,"authorizations":deepcopy(continuation.AUTHORIZATIONS),"cases":[deepcopy(case)]}
        run={"schema":"metaclaw.hfss_model_preparation_run/1","status":"partial_failed","stage":"finished","accepted":False,
            "finished_at":"2026-11-01T09:00:00.000+00:00","qualified":False,"authorizations":deepcopy(continuation.AUTHORIZATIONS),
            "analyze_calls":0,"native_call_trace":deepcopy(trace),"cleanup":{"accepted":True,"api_returned_true":True,
                "owned_process_exited":True,"baseline_untouched":True,"forced_termination":False},
            "session":{"pid":1000,"runner_pid":1001,"port":9100,"creation_time":123.45,"version":"2024.2","executable":str(continuation.AEDT_EXE)},
            "cases":[{"case_id":"CASE","accepted":False,"project_path":str(original),"receipt_path":str(original.parent/"receipt.yaml")}]}
        provenance={"schema":continuation.SOURCE_SCHEMA,"parent_run_root":str(parent),"parent_run_report":run,"parent_config":config,
            "parent_case_config":case,"parent_canonical":deepcopy(canonical),"source_project_path":str(original),
            "manifest_bound_project_path":str(payload),"staged_project_path":str(working),"design_name":"Model"}
        events=[];desktop=Desktop(events);project=Project(working);desktop.projects[project.GetName()]=project
        app=App(desktop,project,events);apps=[app];fault={"value":None}
        def validate(value):assert value==canonical
        monkeypatch.setattr(continuation,"validate_preparation_contract",validate)
        def read_geometry(value,contract,mapping,**options):
            assert contract is canonical and mapping==receipt["construction_geometry"]["asset_mapping"]
            phase=sum(event[0]=="read_geometry" for event in events)
            events.append(("read_geometry",str(value.oproject.path)))
            if fault["value"]==f"geometry{phase}":raise RuntimeError("geometry readback failed")
            extras=["PreparationAir","PrepSampleRotor1"]
            if fault["value"]==f"extra{phase}":extras.append("UnexpectedSolid")
            if fault["value"]==f"missing{phase}":extras=[]
            return {"unmapped_native_objects":sorted(extras),"length_unit":"mm"}
        def read_em(value,contract,construction,**options):
            assert contract is canonical and construction==receipt["construction_em"]
            assert Path(options["project_path"])==value.oproject.path
            phase=sum(event[0]=="read_em" for event in events)
            events.append(("read_em",str(value.oproject.path)))
            if fault["value"]==f"em{phase}":raise RuntimeError("EM readback failed")
            if fault["value"]=="source_mutation":working.write_bytes(b"CHANGED_SOURCE")
            return {"native_output_definitions_verified":True}
        def factory(**options):
            events.append(("bind",deepcopy(options)))
            if fault["value"]=="stale":return apps[-1]
            result=App(desktop,desktop.projects[options["project"]],events)
            if fault["value"]=="wrong_design":result.odesign=SimpleNamespace(GetName=lambda:"WRONG")
            if fault["value"]=="wrong_reopened_path":result.oproject=Project(root/"wrong/model.aedt")
            apps.append(result)
            return result
        def forbidden(*args,**kwargs):pytest.fail("Continuation attempted import, transform, constructor, unit setter or new native trace")
        monkeypatch.setattr(geometry,"readback_geometry",read_geometry);monkeypatch.setattr(em,"readback_em",read_em)
        for module,name in ((geometry,"prepare_geometry"),(em,"prepare_em"),(units,"set_native_length_unit"),
                            (transaction,"NativeCallTrace")):
            monkeypatch.setattr(module,name,forbidden)
        value=SimpleNamespace(**locals())
        def call(**overrides):
            options=dict(source_receipt=receipt,source_provenance=provenance,desktop=desktop,hfss_factory=factory,backend=object(),delivery_path=delivery)
            options.update(overrides)
            return continuation.reverify_prepared_one(app,canonical,target,**options)
        value.call=call
        yield value


def test_complete_source_c_and_j_proofs_use_fresh_wrappers_without_reimport(harness):
    h=harness;before=(deepcopy(h.canonical),deepcopy(h.receipt),deepcopy(h.provenance))
    original=h.original.read_bytes();result=h.call()
    assert result["accepted"] and result["native_created"] and not result["native_created_in_this_session"]
    assert result["source_native_readback_verified"] and result["native_reopened"] and result["retained_native_reopen_verified"]
    assert result["creation_origin"]["parent_session"]==h.run["session"]
    assert result["original_staged_source_unchanged"] and result["no_reimport_no_transform"]
    assert result["readiness"]["solve_ready"] is False and result["readiness"]["setup_ready"] is False
    assert result["qualified"] is False and result["authorizations"]==continuation.AUTHORIZATIONS
    assert [event[0] for event in h.events]==["read_geometry","read_em","save","close","open","bind","read_geometry","read_em",
                                            "save","close","open","bind","read_geometry","read_em","close"]
    assert len(h.apps)==3 and len({id(app) for app in h.apps})==3
    assert h.original.read_bytes()==h.working.read_bytes()==h.payload.read_bytes()==original
    assert (h.canonical,h.receipt,h.provenance)==before
    assert not h.desktop.projects


@pytest.fixture
def draft_harness(harness,monkeypatch):
    h=harness;retained=h.root/'historical-retained/model.aedt';retained.parent.mkdir();retained.write_bytes(h.original.read_bytes())
    h.provenance.update(recovery_mode=continuation.DRAFT_NOTES_MODE,source_project_path=str(retained),
                        parent_working_project_path=str(h.original))
    h.case['retained_project_path']=str(retained)
    h.config['cases'][0]=deepcopy(h.case)
    h.receipt.update(accepted=True,status='native_saved_reopened_geometry_draft',preparation_scope='geometry_only_draft',
        full_contract_verified=False,readiness={'setup_ready':False},retained_project_path=str(retained),
        retained_native_saved=True,retained_native_reopen_verified=True)
    h.receipt.pop('construction_em');h.run['cases'][0]['accepted']=True
    monkeypatch.setattr(metadata,'blocked_draft_request',lambda canonical,mapping:{'requested_mode_count_per_port':650})
    h.native_probe_options=[]
    def read_geo(app,canonical,mapping,**options):
        h.native_probe_options.append(options)
        h.events.append(('read_geometry',str(app.oproject.path)))
        if h.fault['value']=='geometry':raise RuntimeError('geometry differs')
        return {'unmapped_native_objects':['Extra'] if h.fault['value']=='extra' else []}
    def registry(app):
        h.events.append(('empty_registry',str(app.oproject.path)))
        if h.fault['value']=='active_em':raise ValueError('active EM definitions present')
        return {'boundaries':[],'excitations':[],'setups':[]}
    def write_notes(app,canonical,mapping,*,existing_project_path):
        assert Path(existing_project_path)==h.working
        h.events.append(('write_notes',str(existing_project_path)))
        if h.fault['value']=='notes_write':raise ValueError('existing Notes must be preserved')
        return {'native_notes_written':True,'setup_ready':False}
    def read_notes(app,canonical,mapping,*,project_path):
        assert app.oproject.path==Path(project_path)
        h.events.append(('read_notes',str(project_path)))
        if h.fault['value']=='notes_read':raise ValueError('saved Notes differ')
        return {'verified':True,'native_ports_created':False,'setup_ready':False}
    monkeypatch.setattr(geometry,'readback_geometry',read_geo)
    monkeypatch.setattr(metadata,'_empty_em_registry',registry)
    monkeypatch.setattr(metadata,'write_blocked_draft_metadata',write_notes)
    monkeypatch.setattr(metadata,'verify_blocked_draft_metadata',read_notes)
    h.historical_retained=retained
    return h


@pytest.mark.parametrize('strategy',['clipboard_clone','native_duplicate_translate'])
def test_blocked_notes_augmentation_preserves_originals_and_freshly_reopens_new_c_and_j(draft_harness,strategy):
    h=draft_harness;before=[path.read_bytes() for path in (h.original,h.historical_retained,h.working,h.payload)]
    result=h.call(component_probe_strategy=strategy)
    assert result['accepted'] and result['status']=='native_saved_reopened_geometry_draft'
    assert result['notes_augmentation_only'] and result['preparation_scope']=='geometry_only_draft'
    assert not result['full_contract_verified'] and not result['readiness']['native_setup_definitions_verified']
    assert not result['readiness']['setup_ready'] and result['native_ports_created'] is False
    assert 'construction_em' not in result and 'reopened_em' not in result
    assert result['reopened_draft_metadata']['verified'] and result['retained_draft_metadata']['verified']
    assert [event[1] for event in h.events if event[0]=='read_notes']==[str(h.target),str(h.delivery)]
    assert sum(event[0]=='write_notes' for event in h.events)==1
    assert not any(event[0]=='read_em' for event in h.events) and not h.desktop.projects
    assert [path.read_bytes() for path in (h.original,h.historical_retained,h.working,h.payload)]==before
    assert result['component_probe_strategy']==strategy
    assert len(h.native_probe_options)==3
    assert all(option.get('component_probe_strategy','clipboard_clone')==strategy for option in h.native_probe_options)


def test_other_recovery_does_not_silently_gain_native_duplicate_strategy(harness):
    with pytest.raises(RuntimeError,match='only for explicit Notes or unreceipted'):
        harness.call(component_probe_strategy='native_duplicate_translate')
    assert not harness.events


@pytest.mark.parametrize('fault',['geometry','extra','active_em','notes_write','notes_read'])
def test_blocked_notes_augmentation_refuses_geometry_registry_or_notes_drift(draft_harness,fault):
    h=draft_harness;h.fault['value']=fault
    with pytest.raises((RuntimeError,ValueError)) as caught:h.call()
    assert caught.value.preparation_receipt['accepted'] is False
    assert not caught.value.preparation_receipt.get('retained_native_reopen_verified',False)
    if fault!='notes_read':assert not h.target.exists() and not h.delivery.exists()


@pytest.mark.parametrize('change',['setup_claim','no_retained_proof','active_em_receipt','wrong_retained_path','accepted_false'])
def test_blocked_notes_augmentation_requires_exact_historical_draft_proof(draft_harness,change):
    h=draft_harness
    if change=='setup_claim':h.receipt['readiness']['setup_ready']=True
    elif change=='no_retained_proof':h.receipt['retained_native_reopen_verified']=False
    elif change=='active_em_receipt':h.receipt['construction_em']={'native_created':True}
    elif change=='wrong_retained_path':h.case['retained_project_path']=str(h.original)
    elif change=='accepted_false':h.receipt['accepted']=False
    with pytest.raises(RuntimeError):h.call()
    assert not h.events and not h.target.exists()


def test_pending_basis_is_preserved_without_dropping_full_em_receipts(harness):
    h=harness;h.receipt["construction_em"]["basis_phase_calibration_pending"]=True
    result=h.call()
    assert result["accepted"] and not result["full_contract_verified"]
    assert result["readiness"]["setup_ready"] is False
    assert result["unsupported_features"][0]["feature"]=="fixed_global_xy_floquet_phasor_binding"
    assert result["source_em"] and result["reopened_em"] and result["retained_em"]


@pytest.mark.parametrize("field",["canonical","no_creation","no_save","no_reopen","no_em","wrong_case","wrong_source_path",
    "wrong_config","wrong_summary","source_trace","parent_trace","no_release","forced","wrong_session","qualified","wrong_stage"])
def test_invalid_parent_provenance_refuses_before_any_native_save(harness,field):
    h=harness
    if field=="canonical":h.provenance["parent_canonical"]["unexpected"]=True
    if field=="no_creation":h.receipt["native_created"]=False
    if field=="no_save":h.receipt["native_saved"]=False
    if field=="no_reopen":h.receipt["native_reopened"]=False
    if field=="no_em":del h.receipt["construction_em"]
    if field=="wrong_case":h.receipt["case_id"]="OTHER"
    if field=="wrong_source_path":h.receipt["project_path"]=str(h.original.parent/"other.aedt")
    if field=="wrong_config":h.case["project_path"]="outputs/999/model.aedt"
    if field=="wrong_summary":h.run["cases"][0]["receipt_path"]=str(h.original.parent/"other.yaml")
    if field=="source_trace":h.receipt["native_call_trace"]["native_method_counts"]["Analyze"]=1
    if field=="parent_trace":h.run["native_call_trace"]["blocked_analysis_attempts"]=[{"method":"Analyze"}]
    if field=="no_release":h.run["cleanup"]["api_returned_true"]=False
    if field=="forced":h.run["cleanup"]["forced_termination"]=True
    if field=="wrong_session":h.run["session"]["version"]="2025.2"
    if field=="qualified":h.receipt["qualified"]=True
    if field=="wrong_stage":h.receipt["stage"]="geometry_materials"
    with pytest.raises(RuntimeError):h.call()
    assert h.events==[] and not h.target.exists() and not h.delivery.exists()


def test_prelaunch_source_validation_allows_missing_working_copy_only(harness):
    h=harness;h.working.unlink()
    result=continuation.validate_reverification_source(h.canonical,h.receipt,h.provenance)
    assert result["source_provenance_verified"] and result["native_readback_still_required"]
    with pytest.raises(RuntimeError,match="source is missing"):h.call()
    h.payload.unlink()
    with pytest.raises(RuntimeError,match="source is missing"):
        continuation.validate_reverification_source(h.canonical,h.receipt,h.provenance)


@pytest.mark.parametrize("which",["target","delivery","source_target","payload_target"])
def test_overwrite_or_source_path_alias_is_refused_before_readbacks(harness,which):
    h=harness
    if which=="target":h.target.write_bytes(b"PRESERVE")
    if which=="delivery":h.delivery.parent.mkdir();h.delivery.write_bytes(b"PRESERVE")
    if which=="source_target":h.target=h.original
    if which=="payload_target":h.target=h.payload
    if which in {"source_target","payload_target"}:
        with pytest.raises(RuntimeError):continuation.reverify_prepared_one(h.app,h.canonical,h.target,source_receipt=h.receipt,
            source_provenance=h.provenance,desktop=h.desktop,hfss_factory=h.factory,backend=object())
    else:
        with pytest.raises(RuntimeError):h.call()
    assert h.events==[]
    if which=="target":assert h.target.read_bytes()==b"PRESERVE"
    if which=="delivery":assert h.delivery.read_bytes()==b"PRESERVE"


@pytest.mark.parametrize("fault",["geometry0","em0","extra0","missing0","source_mutation"])
def test_independent_source_failure_never_saves_or_repairs(harness,fault):
    h=harness;h.fault["value"]=fault
    with pytest.raises(RuntimeError) as caught:h.call()
    assert not any(event[0]=="save" for event in h.events)
    assert caught.value.preparation_receipt["accepted"] is False
    assert not h.target.exists() and not h.delivery.exists()


@pytest.mark.parametrize("fault",["geometry1","em1","extra1","geometry2","em2","extra2","stale","wrong_design","wrong_reopened_path"])
def test_c_and_j_reopen_require_fresh_full_native_readbacks(harness,fault):
    h=harness;h.fault["value"]=fault
    with pytest.raises(RuntimeError) as caught:h.call()
    result=caught.value.preparation_receipt
    assert result["accepted"] is False and not result.get("retained_native_reopen_verified",False)
    assert result["native_created_in_this_session"] is False
    assert result["original_staged_source_unchanged"]


@pytest.mark.parametrize("fault",["save","close","open"])
def test_native_lifecycle_failures_are_not_accepted(harness,fault):
    h=harness;h.desktop.fault=fault
    with pytest.raises(RuntimeError) as caught:h.call()
    assert not caught.value.preparation_receipt["accepted"]


def test_wrong_owner_guard_path_or_working_bytes_are_rejected(harness,monkeypatch):
    h=harness
    h.desktop.aedt_process_id=1000
    with pytest.raises(RuntimeError,match="new owned Desktop"):h.call()
    h.desktop.aedt_process_id=9000
    monkeypatch.setattr(Project.__Invoke__,"_metaclaw_prepare_only",False)
    with pytest.raises(RuntimeError,match="shared native"):h.call()
    monkeypatch.setattr(Project.__Invoke__,"_metaclaw_prepare_only",True)
    h.app.oproject.path=h.original
    with pytest.raises(RuntimeError,match="Native project path|opened prepared Model"):h.call()
    h.app.oproject.path=h.working;h.working.write_bytes(b"UNBOUND")
    with pytest.raises(RuntimeError,match="differs from manifest"):h.call()
    assert not any(event[0]=="save" for event in h.events)


def interrupted(h,monkeypatch):
    """A closed accepted case inside an interrupted, unclosed parent batch."""
    original=h.root/"historical/model.aedt";original.parent.mkdir();original.write_bytes(h.payload.read_bytes())
    h.provenance.update(recovery_mode=continuation.INTERRUPTED_MODE,
        parent_working_project_path=str(h.original),source_project_path=str(original))
    h.receipt.update(accepted=True,status="native_saved_reopened_verified",stage="complete",
        retained_project_path=str(original),retained_native_saved=True,retained_native_reopen_verified=True,
        full_contract_verified=True)
    h.run.update(status="starting",stage="geometry_materials",cases=[{**h.run["cases"][0],"accepted":True}])
    for key in ("cleanup","finished_at","native_call_trace"):h.run.pop(key)
    executable="C:/managed/python.exe"
    native={"role":"native",**{key:h.run["session"][key] for key in ("pid","creation_time","executable")}}
    actors=[{"role":"owner","pid":1004,"creation_time":111.25,"executable":executable},
        {"role":"controller","pid":1003,"creation_time":None,"executable":None},
        {"role":"supervisor","pid":1002,"creation_time":112.5,"executable":executable},
        {"role":"worker","pid":1001,"creation_time":113.5,"executable":executable},native]
    value={"schema":"metaclaw.hfss_interrupted_preparation_parent/1",
        "owner_failure":{"status":"interrupted_by_owner_status_publication_error","historical_state_preserved":True,
            "saved_projects_preserved":True,"native_completion_inferred":False,"cause":"WinError5 os.replace",
            "owner_pid":1004,"owner_creation_time":111.25},
        "owner_state":{"owner_pid":1004,"status":"running","running_jobs":[{"run_root":str(h.parent),"controller_pid":1003}]},
        "actor_identities":actors,"parent_native_lease":deepcopy(h.run["session"]),"controller_creation_time_recorded":False}
    for actor in actors:
        if actor["role"] in ("worker","supervisor"):
            value[actor["role"]+"_bootstrap"]={"schema":"metaclaw.hfss_bound_runtime_bootstrap/3.0","accepted":True,
                "role":actor["role"],"identity":{"pid":actor["pid"],"creation_time_ns":int(actor["creation_time"]*1e9),
                                                "executable":actor["executable"]}}
    h.provenance["interrupted_parent"]=value
    monkeypatch.setattr(continuation,"_identity_observation",lambda identity:{"recorded_identity_alive":False,"pid_exists":False})
    return original,value


def test_interrupted_accepted_case_uses_one_readback_and_no_saveas(harness,monkeypatch):
    h=harness;original,value=interrupted(h,monkeypatch)
    prior=(deepcopy(h.provenance),deepcopy(h.receipt),original.read_bytes(),h.original.read_bytes())
    result=h.call()
    assert result["accepted"] and result["status"]=="verified_existing_native_model"
    assert result["verified_existing_project_path"]==str(original)
    assert result["recovery_evidence_only"] and result["verified_existing_project_readback"]
    assert result["no_native_saveas"] and not result["native_saved_in_this_session"]
    assert not result["native_created_in_this_session"] and result["historical_retained_source_unchanged"]
    assert result["creation_origin"]["parent_interruption"]==value
    assert result["creation_origin"]["parent_normal_api_release_verified"] is False
    assert "retained_project_path" not in result and not h.target.exists() and not h.delivery.exists()
    assert [event[0] for event in h.events]==["read_geometry","read_em","close"]
    assert (h.provenance,h.receipt,original.read_bytes(),h.original.read_bytes())==prior
    assert result["analyze_calls"]==0 and result["readiness"]["solve_ready"] is False


@pytest.mark.parametrize("defect",["not_accepted","no_j_readback","no_j_save","case_trace","different_original",
    "native_alive","controller_ambiguous","native_lease","worker_bootstrap","duplicate_actor","wrong_owner",
    "owner_unknown","forged_terminal","owner_completion_claim","case_absent","native_session"])
def test_interrupted_source_defects_fail_before_readback(harness,monkeypatch,defect):
    h=harness;original,value=interrupted(h,monkeypatch)
    if defect=="not_accepted":h.receipt["accepted"]=False
    if defect=="no_j_readback":h.receipt["retained_native_reopen_verified"]=False
    if defect=="no_j_save":h.receipt["retained_native_saved"]=False
    if defect=="case_trace":h.receipt["native_call_trace"]["native_method_counts"]["AnalyzeAll"]=1
    if defect=="different_original":h.provenance["source_project_path"]=str(h.root/"other.aedt")
    if defect in ("native_alive","controller_ambiguous"):
        role="native" if defect=="native_alive" else "controller"
        monkeypatch.setattr(continuation,"_identity_observation",lambda identity:{"recorded_identity_alive":identity["role"]==role})
    if defect=="native_lease":value["parent_native_lease"]["port"]+=1
    if defect=="worker_bootstrap":value["worker_bootstrap"]["identity"]["creation_time_ns"]+=1000000000
    if defect=="duplicate_actor":value["actor_identities"].append(deepcopy(value["actor_identities"][0]))
    if defect=="wrong_owner":value["owner_state"]["running_jobs"][0]["run_root"]=str(h.root/"other")
    if defect=="owner_unknown":value["actor_identities"][0]["creation_time"]=None
    if defect=="forged_terminal":h.run["finished_at"]="2026-11-01T09:00:00.000Z"
    if defect=="owner_completion_claim":value["owner_failure"]["native_completion_inferred"]=True
    if defect=="case_absent":h.run["cases"]=[]
    if defect=="native_session":h.run["session"]["version"]="2025.2"
    with pytest.raises(RuntimeError):h.call()
    assert not h.events and not h.target.exists() and not h.delivery.exists()


@pytest.mark.parametrize("fault",["geometry0","em0","extra0","missing0","source_mutation"])
def test_interrupted_readback_failure_never_saves(harness,monkeypatch,fault):
    h=harness;original,value=interrupted(h,monkeypatch);h.fault["value"]=fault
    before=original.read_bytes()
    with pytest.raises(RuntimeError) as error:h.call()
    assert error.value.preparation_receipt["accepted"] is False
    assert not any(event[0]=="save" for event in h.events)
    assert original.read_bytes()==before


def test_exact_old_identity_absence_allows_reused_pid_only_with_recorded_creation(monkeypatch):
    import psutil
    process=SimpleNamespace(pid=123,create_time=lambda:500.0,exe=lambda:"C:/other/git.exe")
    monkeypatch.setattr(psutil,"Process",lambda pid:process)
    observed=continuation._identity_observation({"pid":123,"creation_time":100.0,"executable":"C:/managed/python.exe"})
    assert observed["pid_reused"] and not observed["recorded_identity_alive"]
    assert continuation._identity_observation({"pid":123,"creation_time":None})["recorded_identity_alive"]
    assert continuation._identity_observation({"pid":123,"creation_time":500.0,"executable":"C:/other/git.exe"})["recorded_identity_alive"]


def saved_source(h,monkeypatch,*,retained=True):
    historical,_=interrupted(h,monkeypatch)
    h.case["retained_project_path"]=str(historical)
    h.config["cases"]=[deepcopy(h.case)]
    if not retained:historical.unlink()
    original=historical if retained else h.original
    h.provenance.update(recovery_mode=continuation.SAVED_MODE,source_project_path=str(original))
    h.run["cases"]=[]
    history={"schema":continuation.SAVED_HISTORY_SCHEMA,"case_id":"CASE","source_project_path":str(original),
        "parent_working_project_path":str(h.original),"source_location":"retained" if retained else "working",
        "source_bytes":original.stat().st_size,"source_file_identity":list(continuation._state(original)),
        "case_receipt_available":False,"historical_case_terminal_native_trace_available":False,
        "historical_creation_and_transform_execution_recorded":False,"historical_terminal_zero_analyze_verified":False,
        "parent_reported_analyze_calls":0}
    h.receipt.clear();h.receipt.update(history)
    h.source_audit_options=[]
    def audit(app,canonical,path,**options):
        h.source_audit_options.append(options)
        assert canonical is h.canonical and Path(path)==app.oproject.path
        index=sum(event[0]=="audit" for event in h.events)
        h.events.append(("audit",str(path)))
        if h.fault["value"]==f"audit{index}":raise RuntimeError("independent saved source audit failed")
        if h.fault["value"]=="mutate_original":original.write_bytes(b"SOURCE_CHANGED")
        return ({"schema":"metaclaw.hfss_preparation_geometry/1","accepted":True,"current_installed_pose_verified":True,
                 "historical_transform_execution_recorded":False,"connected_components_verified":True,
                 "connected_component_verification_pending":False},
                {"native_output_definitions_verified":True},{"native_created":False,"basis_phase_calibration_pending":False})
    monkeypatch.setattr(continuation,"_audit_saved_model",audit)
    return original,history


@pytest.mark.parametrize("retained",[True,False])
@pytest.mark.parametrize('strategy',['clipboard_clone','native_duplicate_translate'])
def test_saved_source_recovery_preserves_missing_history_and_uses_only_required_native_audits(harness,monkeypatch,retained,strategy):
    h=harness;original,history=saved_source(h,monkeypatch,retained=retained)
    before=original.read_bytes();result=h.call(component_probe_strategy=strategy)
    assert result["accepted"] and result["native_artifact_present_and_verified"]
    assert result["native_created"] is False and result["native_created_in_this_session"] is False
    assert result["historical_source_history"]==history and result["historical_case_construction_receipt_available"] is False
    assert result["historical_creation_and_transform_execution_recorded"] is False
    assert result["creation_origin"]["historical_parent_terminal_zero_analyze_verified"] is False
    assert result["historical_source_unchanged"] and original.read_bytes()==before
    assert result["expected_em_plan"]["native_created"] is False
    assert not h.target.exists()
    if retained:
        assert result["recovery_evidence_only"] and result["no_native_saveas"]
        assert "retained_project_path" not in result and not h.delivery.exists()
        assert [event[0] for event in h.events]==["audit","close"]
    else:
        assert not result["recovery_evidence_only"] and result["native_saved_in_this_session"]
        assert result["retained_native_reopen_verified"] and h.delivery.is_file()
        assert result["retained_geometry"]["current_installed_pose_verified"]
        assert [event[0] for event in h.events]==["audit","save","close","open","bind","audit","close"]
    assert not result["readiness"]["solve_ready"] and not result["qualified"]
    assert result['component_probe_strategy']==strategy
    assert all(options.get('component_probe_strategy','clipboard_clone')==strategy for options in h.source_audit_options)


@pytest.mark.parametrize("defect",["invented_trace","invented_history","source_path","source_size","source_identity",
    "different_canonical","parent_analysis","different_parent_case","unknown_location"])
def test_saved_source_false_history_or_binding_is_rejected_before_native_queries(harness,monkeypatch,defect):
    h=harness;original,history=saved_source(h,monkeypatch)
    if defect=="invented_trace":h.receipt["historical_case_terminal_native_trace_available"]=True
    if defect=="invented_history":h.receipt["historical_creation_and_transform_execution_recorded"]=True
    if defect=="source_path":h.receipt["source_project_path"]=str(h.root/"other.aedt")
    if defect=="source_size":h.receipt["source_bytes"]+=1
    if defect=="source_identity":h.receipt["source_file_identity"][3]+=1
    if defect=="different_canonical":h.provenance["parent_canonical"]["extra"]=True
    if defect=="parent_analysis":h.run["analyze_calls"]=1
    if defect=="different_parent_case":h.case["model_id"]="OTHER"
    if defect=="unknown_location":h.receipt["source_location"]="guessed"
    with pytest.raises(RuntimeError):h.call()
    assert not h.events


@pytest.mark.parametrize("fault",["audit0","audit1","mutate_original","stale","wrong_reopened_path"])
def test_saved_working_source_must_pass_full_fresh_retained_audit(harness,monkeypatch,fault):
    h=harness;original,history=saved_source(h,monkeypatch,retained=False);h.fault["value"]=fault
    with pytest.raises(RuntimeError) as error:h.call()
    assert not error.value.preparation_receipt["accepted"]
    if fault in ("audit0","mutate_original"):assert not any(event[0]=="save" for event in h.events)


@pytest.mark.parametrize('strategy',['clipboard_clone','native_duplicate_translate'])
def test_saved_model_wrapper_uses_source_bounds_and_pure_expectations_before_independent_em_readback(monkeypatch,strategy):
    canonical={"model_id":"TEST","model_kind":"finite_assembled_guard_scattering",
        "boundaries":{"periodic":False,"initial_air_padding_mm":1,"padding_sensitivity_multiplier":1.5}}
    hfss=object();path=Path("C:/saved/model.aedt");events=[]
    source_bounds=[[-1,-2,-3],[1,2,3]];records=[{"name":"part","material":"mh81_conductive_pla","model":True,"solve_inside":True}]
    geometry_proof={"accepted":True,"current_installed_pose_verified":True,"historical_transform_execution_recorded":False,
        "connected_components_verified":True,"connected_component_verification_pending":False,"geometry_records":records,
        "expected_physical_bounds_mm":source_bounds,"physical_bounds_mm":[[-1.00001,-2,-3],[1,2,3]]}
    geometry_options=[]
    def source_geometry(*args,**kwargs):geometry_options.append(kwargs);return geometry_proof
    monkeypatch.setattr(geometry,"audit_saved_geometry_pose",source_geometry)
    monkeypatch.setattr(em,"expected_nonphysical_object_names",lambda value:["PreparationAir"])
    def faces(app,expected):
        # Exercise the REAL pure EM region planner with the geometry API's
        # actual2x3 source shape. A nested input formerly failed at runtime.
        assert expected==[-2,-3,-4,2,3,4]
        events.append('bounds');return {"x_min":1}
    monkeypatch.setattr(em,"observe_saved_region_faces",faces)
    monkeypatch.setattr(em,"observe_saved_em_bindings",lambda *args,**kwargs:{"bindings":"independently_observed"})
    def plan(value,**kwargs):
        assert kwargs["physical_bounds_mm"]==[-1,-2,-3,1,2,3] and kwargs["geometry_records"] is records
        assert kwargs["region_faces"]=={"x_min":1} and kwargs["definition_bindings"]=={"bindings":"independently_observed"}
        events.append("pure_plan");return {"native_created":False}
    monkeypatch.setattr(em,"expected_em_plan",plan)
    def read(app,value,expected,**kwargs):
        assert app is hfss and value is canonical and expected=={"native_created":False} and kwargs["project_path"]==path
        events.append("independent_em_readback");return {"verified":True}
    monkeypatch.setattr(em,"readback_em",read)
    result=continuation._audit_saved_model(hfss,canonical,path,backend=object(),asset_paths={},component_probe_strategy=strategy)
    assert result==(geometry_proof,{"verified":True},{"native_created":False})
    assert events==["bounds","pure_plan","independent_em_readback"]
    assert geometry_options[0].get('component_probe_strategy','clipboard_clone')==strategy
    def failed_readback(*args,**kwargs):raise ValueError('EM definition drift')
    monkeypatch.setattr(em,'readback_em',failed_readback)
    with pytest.raises(ValueError) as error:
        continuation._audit_saved_model(hfss,canonical,path,backend=object(),asset_paths={},component_probe_strategy=strategy)
    assert error.value.hfss_completed_saved_geometry_audit==geometry_proof


def test_completed_geometry_evidence_is_retained_when_later_em_expectation_fails(harness,monkeypatch):
    h=harness;saved_source(h,monkeypatch)
    completed={'accepted':True,'current_installed_pose_verified':True,'historical_transform_execution_recorded':False,
               'connected_components_verified':True,'connected_component_verification_pending':False,'assets':[{'asset_id':'ALL_SOURCE_OBJECTS'}]}
    def fail(*args,**kwargs):
        error=ValueError('later EM definition differs');error.hfss_completed_saved_geometry_audit=deepcopy(completed);raise error
    monkeypatch.setattr(continuation,'_audit_saved_model',fail)
    with pytest.raises(ValueError) as error:h.call()
    result=error.value.preparation_receipt
    assert result['source_geometry']==completed and result['source_geometry_audit_completed_before_em_failure'] is True
    assert not result['accepted'] and not result['full_contract_verified']


def test_saved_source_prelaunch_checks_only_frozen_source_geometry_before_native_open(harness,monkeypatch):
    h=harness;saved_source(h,monkeypatch);h.working.unlink();seen=[]
    paths={"original.stl":"frozen.stl"}
    def expected(canonical,*,asset_paths):
        assert canonical is h.canonical and asset_paths is paths
        seen.append("source_expected")
        return {"native_calls_performed":False}
    monkeypatch.setattr(geometry,"expected_saved_geometry",expected)
    result=continuation.validate_reverification_source(h.canonical,h.receipt,h.provenance,asset_paths=paths)
    assert result["source_geometry_preflight_verified"] and result["native_readback_still_required"]
    assert seen==["source_expected"] and not h.events


def test_saved_geometry_failure_retains_actual_diagnostic_without_repair(harness,monkeypatch):
    h=harness;saved_source(h,monkeypatch)
    diagnostic={"source_expectation":{"assets":["CASE"]},"native_observation":{"objects":["wrong"]},"error":"bounds differ"}
    def fail(*args,**kwargs):
        error=RuntimeError("bounds differ");error.hfss_saved_geometry_pose_diagnostic=diagnostic;raise error
    monkeypatch.setattr(continuation,"_audit_saved_model",fail)
    with pytest.raises(RuntimeError) as error:h.call()
    assert error.value.preparation_receipt["saved_geometry_pose_diagnostic"]==diagnostic
    assert not any(event[0]=="save" for event in h.events)
