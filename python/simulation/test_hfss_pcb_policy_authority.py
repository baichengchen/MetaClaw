"""No-launch PCB policy authority and real canonical validation boundaries."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import pytest
from simulation.adapters.hfss_construction import closed_resource_policy as authority
from simulation.adapters.hfss_construction import pcb_line_contract as pcb
from simulation.adapters.hfss_construction import pcb_line_v2 as v2
from simulation.adapters.hfss_construction import pcb_line_canonical as canonical
from simulation.adapters.hfss_construction import canonical_design as design, data_protocol as data


@pytest.fixture
def scratch():
    import tempfile
    with tempfile.TemporaryDirectory(prefix='pcb-policy-',dir=Path(__file__).parents[2]/'tmp')as value:
        yield Path(value)


@pytest.mark.parametrize('case',pcb.CASES+v2.CASES)
def test_factory_and_projection_never_need_host_renderer(monkeypatch,case):
    from simulation.adapters.hfss_construction import backend
    monkeypatch.setattr(backend,'load_backend',lambda:pytest.fail('host renderer dependency reached'))
    value=canonical.bind_v2(case)if case in v2.CASES else canonical.bind(case)
    plain=canonical.projection(value)
    assert plain['studies'][0]['solver_hints']['resource_policy']==pcb.resource_policy()
    assert design.validate_design(value)['kind']==value['metadata']['canonical_design']['kind']


def role_module(scratch,role):
    owner=scratch/role
    base=owner/'hfss'if role=='bound'else owner
    module=base/'simulation/adapters/hfss_construction/closed_resource_policy.py'
    module.parent.mkdir(parents=True)
    shutil.copyfile(authority.__file__,module)
    target=base/'resource-policy.yaml'if role=='bound'else base/'simulation/adapters/assets/resource-policy-v1.yaml'
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(authority._FROZEN_POLICY)
    if role=='bound':(owner/'bound-input-manifest.yaml').write_text('source-only role fixture; not runtime admission')
    spec=importlib.util.spec_from_file_location('source_only_policy_'+role,module)
    loaded=importlib.util.module_from_spec(spec);spec.loader.exec_module(loaded)
    return loaded,target


@pytest.mark.parametrize('role',['installed','bound'])
def test_exact_role_asset_equals_existing_embedded_identity(scratch,role):
    loaded,_=role_module(scratch,role)
    from simulation.adapters.hfss_construction.backend import load_backend
    h=load_backend()
    expected=pcb.resource_policy_values(h.CLOSED_RESOURCE_POLICY_ID,h.CLOSED_RESOURCE_POLICY_SOURCE_URI,
        h.CLOSED_RESOURCE_POLICY_SHA256,h.CLOSED_RESOURCE_POLICY_BYTE_COUNT)
    assert pcb.resource_policy_values(**loaded.identity())==expected
    assert expected['requested_tasks']==1 and expected['requested_cores']==4 and expected['requested_gpus']==0


@pytest.mark.parametrize('role',['installed','bound'])
@pytest.mark.parametrize('fault',['missing','encoding','content','truncated','directory','role','module-layout'])
def test_asset_absence_role_encoding_and_content_never_fall_back(scratch,role,fault):
    loaded,target=role_module(scratch,role)
    if fault=='missing':target.unlink()
    elif fault=='encoding':target.write_bytes(b'\xef\xbb\xbf'+target.read_bytes())
    elif fault=='content':target.write_bytes(target.read_bytes().replace(b'requested_cores: 4',b'requested_cores: 8'))
    elif fault=='truncated':target.write_bytes(target.read_bytes()[:-1])
    elif fault=='directory':target.unlink();target.mkdir()
    elif fault=='role':loaded.__file__=str(scratch/'wrong/closed_resource_policy.py')
    else:loaded.__file__=str(target)
    with pytest.raises((ValueError,OSError)):loaded.identity()


def test_actual_reparse_ancestor_is_not_hidden_by_resolve(scratch):
    import _winapi
    loaded,_=role_module(scratch,'installed')
    link=scratch/'junction'
    _winapi.CreateJunction(str(scratch/'installed'),str(link))
    try:
        loaded.__file__=str(link/'simulation/adapters/hfss_construction/closed_resource_policy.py')
        with pytest.raises(ValueError,match='reparse'):loaded.identity()
    finally:link.rmdir()


@pytest.mark.parametrize('key,value',[
    ('policy_id','foreign'),('policy_uri','../other'),('policy_sha256','foreign'),('policy_byte_count',0),
    ('requested_tasks',2),('requested_cores',True),('requested_gpus',1),
    ('require_vendor_actual_equals_requested',False),('require_configuration_restoration',False),('extra',True)])
def test_request_cannot_self_certify_policy_identity_or_shape(key,value):
    source=canonical.bind_v2('a2_e8_ports_coarse')
    source['studies'][0]['solver_hints']['resource_policy'][key]=value
    with pytest.raises(ValueError):canonical.projection(source)


def backend_for(value,case):
    import hashlib
    runtime=case/'bound-runtime';runtime.mkdir(parents=True)
    for name in ['project','exports','evidence','checkpoints']:(case/name).mkdir()
    raw=data.document_bytes(value);path=runtime/'hfss/simir_input.yaml';path.parent.mkdir();path.write_bytes(raw)
    declaration=data.document_bytes(dict(schema='metaclaw.canonical-design-input/2',encoding=data.ENCODING,
        simir_byte_sha256=hashlib.sha256(raw).hexdigest(),design=value['metadata']['canonical_design'],parameterized_reconstruction_verified=True))
    writes=[]
    backend=SimpleNamespace(retained_bound_member=lambda b,name:(path,raw)if name=='hfss/simir_input.yaml'else(runtime/name,declaration),
        strict_json_bytes=lambda body,label:data.loads(body),
        require_regular_nonreparse_directory=lambda p,label:None,
        require_windows_result_path_budget=lambda *a,**kw:None,
        validate_bound_resource_policy=lambda *a:dict(valid=True),
        write_json_create_once=lambda *a,**kw:writes.append(a))
    args=SimpleNamespace(run_id='no-native-source',checkpoint_dir=case/'checkpoints',solve=True,preflight=False,
        resource_policy=runtime/'hfss/resource-policy.yaml')
    return args,dict(root=str(runtime),manifest_sha256='source-only',manifest=dict(files={}),files={}),path,backend,writes


@pytest.mark.parametrize('fault',['source','encoding','destination'])
def test_actual_prepare_dispatch_unsafe_refusal_is_bounded_stderr_only(monkeypatch,scratch,capsys,fault):
    value=canonical.bind_v2('a2_e8_ports_coarse')
    if fault=='source':value['nodes'][0]['label']='changed'
    if fault=='encoding':value['metadata']['canonical_design']['request_encoding']='foreign'
    case=scratch/'case';args,bound,path,backend,writes=backend_for(value,case)
    monkeypatch.setattr(design,'admission',lambda *a,**kw:pytest.fail('native/license admission reached'))
    unsafe=scratch/'never-create-unsafe'
    code,report=design.dispatch(args,bound_runtime=bound,input_path=path,project_path=case/'project/CanonicalDesign.aedt',
        export_dir=unsafe if fault=='destination'else case/'exports',evidence_dir=case/'evidence',backend=backend)
    assert code==2 and not report['success']and not report.get('report_destination_verified')
    assert writes==[] and not unsafe.exists()
    captured=capsys.readouterr();diagnostic=json.loads(captured.err)
    assert diagnostic['schema']=='metaclaw.hfss-canonical-validation-error/1'
    assert diagnostic['error']['type']=='ValueError' and diagnostic['success']is False
    assert len(captured.err.encode())<4096
    assert not (case/'project/CanonicalDesign.aedt').exists()


def test_diagnostic_is_bounded_even_for_nonascii_exception_and_run(monkeypatch,scratch,capsys):
    args=SimpleNamespace(run_id='\u03bb'*5000)
    def refuse(*a,**kw):raise type('\u03bb'*5000,(ValueError,),{})('\u03bb'*5000)
    monkeypatch.setattr(design,'prepare',refuse)
    code,report=design.dispatch(args,bound_runtime={},input_path=scratch/'missing',project_path=scratch/'missing',
        export_dir=scratch/'unsafe',evidence_dir=scratch/'unsafe',backend=SimpleNamespace())
    captured=capsys.readouterr()
    assert code==2 and not report['success']and len(captured.err.encode())<4096
    assert json.loads(captured.err)['report_destination_verified']is False
    assert not(scratch/'unsafe').exists()


def test_verified_report_path_keeps_existing_file_report_contract(monkeypatch,scratch,capsys):
    value=canonical.bind_v2('a2_e8_ports_coarse');case=scratch/'case'
    args,bound,path,backend,writes=backend_for(value,case)
    def write(path,value):
        writes.append(path)
        with path.open('x')as stream:json.dump(value,stream)
    backend.write_json_create_once=write;backend.json_safe=lambda value:value
    def refuse(*a,**kw):raise ValueError('source-only admission refusal')
    monkeypatch.setattr(design,'admission',refuse)
    code,report=design.dispatch(args,bound_runtime=bound,input_path=path,project_path=case/'project/CanonicalDesign.aedt',
        export_dir=case/'exports',evidence_dir=case/'evidence',backend=backend)
    assert code==2 and report['report_destination_verified']and not report['success']
    assert {p.name for p in writes}=={'hfss-run-report.yaml','hfss-output-manifest.yaml'}
    assert all(p.parent==case/'evidence'for p in writes)
    assert capsys.readouterr().err==''
