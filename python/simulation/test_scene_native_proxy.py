from metaclaw_core import yaml_wire
from unittest.mock import patch

import pytest

from metaclaw_core.scene_coverage import coverage_solver_catalog
from scene_native_proxy import forward_native_ris


def test_routes_and_remote_origins_are_closed(monkeypatch):
    for path in ['jobs/../../etc','status?x=1','anything','jobs/abc/result']:
        assert forward_native_ris(path,'GET')[1]==404
    monkeypatch.setenv('SIONNA_RIS_SERVICE_URL','http://example.com:8797')
    status,code=forward_native_ris('status','GET')
    assert code==200 and not status['ready'] and 'loopback' in status['reason']


def test_unavailable_status_is_actionable_not_analytical_success(monkeypatch):
    monkeypatch.setenv('SIONNA_RIS_SERVICE_URL','http://127.0.0.1:8797')
    with patch('urllib.request.OpenerDirector.open',side_effect=OSError('connection refused')):
        data,code=forward_native_ris('status','GET')
    assert code==200 and data['ready'] is False
    assert 'connection refused' in data['reason']
    assert 'coverage' not in data


def test_posts_require_json_object():
    assert forward_native_ris('jobs','POST',[])[1]==422
    assert forward_native_ris('jobs','POST',{'x':'a'*3000})[1]==422


class _Response:
    def __init__(self,data,status=200):
        self.status=status
        self.raw=yaml_wire.encode_payload(data)
        self.headers={'Content-Type':yaml_wire.CONTENT_TYPE}

    def __enter__(self):return self
    def __exit__(self,*args):return False
    def read(self,limit):return self.raw[:limit]


JOB_ID='a'*32
SERVICE_OPERATIONS=[('status','GET'),('jobs','POST'),(f'jobs/{JOB_ID}','GET'),
                    (f'jobs/{JOB_ID}/result','GET'),(f'jobs/{JOB_ID}/cancel','POST')]


@pytest.mark.parametrize('service_path,method',SERVICE_OPERATIONS)
def test_namespaced_sionna_alias_is_exact_legacy_transport(monkeypatch,service_path,method):
    monkeypatch.setenv('SIONNA_RIS_SERVICE_URL','http://127.0.0.1:8797')
    payload={'scenePreset':'house_reference','gridStepM':1.,'maxCandidates':1,
             'frequencyHz':60e9,'risPlacement':{'positionM':[8.6,.3,1.35],'yawDeg':75.}}
    schema='metaclaw.sionna-ris-status/1' if service_path=='status' else 'metaclaw.sionna-ris-result/1' if service_path.endswith('/result') else 'metaclaw.sionna-ris-job/1'
    native={'schema':schema,'retainedNativeField':{'unchanged':[1,None,'native']}}
    code=202 if method=='POST' else 200
    requests=[]

    def opened(request,timeout):
        requests.append((request.full_url,request.get_method(),request.data,request.get_header('Content-type'),timeout))
        return _Response(native,code)

    with patch('urllib.request.OpenerDirector.open',side_effect=opened):
        old=forward_native_ris(service_path,method,payload)
        selected=forward_native_ris('solvers/sionna/'+service_path,method,payload)
    assert old==selected==(native,code)
    assert len(requests)==2 and requests[0]==requests[1]
    assert requests[0][0]=='http://127.0.0.1:8797/'+service_path
    assert requests[0][1]==method and requests[0][3]==yaml_wire.CONTENT_TYPE and requests[0][4]==10
    assert requests[0][2]==(yaml_wire.encode_payload(payload) if method=='POST' else None)


def test_catalog_is_inert_and_rayd_has_its_own_transport(monkeypatch):
    monkeypatch.setenv('SIONNA_RIS_SERVICE_URL','http://example.invalid/not-loopback')
    monkeypatch.setenv('WITWIN_RIS_SERVICE_URL','http://127.0.0.1:8800')
    with patch('urllib.request.build_opener',side_effect=AssertionError('Catalog network request')):
        assert forward_native_ris('solvers','GET')==(coverage_solver_catalog(),200)
    with patch('scene_native_proxy._forward_sionna_native_ris',side_effect=AssertionError('Sionna fallback')) as fallback:
        for service_path,method in SERVICE_OPERATIONS:
            suffix='status' if service_path=='status' else 'result' if service_path.endswith('/result') else 'job'
            native={'schema':f'metaclaw.witwin-ris-{suffix}/1','solverId':'witwin-rayd','evidenceModel':'native_rt_plus_ideal_scalar_aperture'}
            with patch('urllib.request.OpenerDirector.open',return_value=_Response(native)) as opened:
                assert forward_native_ris('solvers/witwin-rayd/'+service_path,method,{})==(native,200)
                assert opened.call_args.args[0].full_url=='http://127.0.0.1:8800/'+service_path
        fallback.assert_not_called()


@pytest.mark.parametrize('target',['https://127.0.0.1:8800','http://localhost:8800','http://example.com:8800','http://127.0.0.1:8800/path','http://127.0.0.1:8800?host=remote'])
def test_witwin_origin_cannot_be_remote_or_rewritten(monkeypatch,target):
    monkeypatch.setenv('WITWIN_RIS_SERVICE_URL',target)
    with patch('urllib.request.OpenerDirector.open',side_effect=AssertionError('Invalid origin reached network')):
        data,code=forward_native_ris('solvers/witwin-rayd/status','GET')
    assert code==200 and data['ready'] is False and 'WITWIN_RIS_SERVICE_URL' in data['reason']


@pytest.mark.parametrize('bad',[{'schema':'metaclaw.sionna-ris-status/1','ready':True}, {'schema':'metaclaw.witwin-ris-status/1','ready':True}, {'schema':'metaclaw.witwin-ris-status/1','solverId':'sionna','ready':True}])
def test_witwin_rejects_wrong_listener_identity(bad):
    with patch('urllib.request.OpenerDirector.open',return_value=_Response(bad)):
        data,code=forward_native_ris('solvers/witwin-rayd/status','GET')
    assert code==200 and data['ready'] is False


def test_witwin_missing_service_is_specific_and_never_estimated():
    with patch('urllib.request.OpenerDirector.open',side_effect=OSError('connection refused')):
        data,code=forward_native_ris('solvers/witwin-rayd/status','GET')
        failed,status=forward_native_ris('solvers/witwin-rayd/jobs','POST',{})
    assert code==200 and data['ready'] is False and 'WiTwin RayD service unavailable: connection refused' in data['reason']
    assert status==503 and 'connection refused' in failed['error']
    assert not any(key in data for key in ('coverage','result','native'))


@pytest.mark.parametrize('path,method',[
    ('solvers','POST'),('solvers/unknown/status','GET'),('solvers/witwin/jobs','POST'),
    ('solvers/witwin-maxwell/status','GET'),('solvers//status','GET'),
    ('solvers/sionna/status?host=remote','GET'),('solvers/sionna/../status','GET'),
    ('solvers/witwin-rayd/jobs/abc','GET'),('solvers/witwin-rayd/jobs','GET'),
    ('solvers/witwin-rayd/status','POST'),(f'solvers/witwin-rayd/jobs/{JOB_ID}/cancel','GET'),
    ('solvers/witwin-rayd/jobs/%2e%2e/result','GET'),('solvers/sionna/status','HEAD'),
])
def test_unsupported_solver_ids_and_routes_do_not_dispatch(path,method):
    with patch('scene_native_proxy._forward_sionna_native_ris',side_effect=AssertionError('Unexpected solver request')) as transport:
        assert forward_native_ris(path,method,{})==({'error':'Unsupported native RIS route'},404)
        transport.assert_not_called()


def test_named_sionna_keeps_actual_connection_failure_and_listener_schema_gate(monkeypatch):
    monkeypatch.setenv('SIONNA_RIS_SERVICE_URL','http://127.0.0.1:8797')
    with patch('urllib.request.OpenerDirector.open',side_effect=OSError('connection refused')):
        old=forward_native_ris('status','GET')
        named=forward_native_ris('solvers/sionna/status','GET')
    assert named==old
    assert named[1]==200 and named[0]['ready'] is False and 'connection refused' in named[0]['reason']
    with patch('urllib.request.OpenerDirector.open',return_value=_Response({'schema':'metaclaw.coverage-solver-status/1','ready':True})):
        data,code=forward_native_ris('solvers/sionna/status','GET')
    assert code==200 and data['ready'] is False
    assert 'not the native RIS service' in data['reason']


def test_named_sionna_keeps_existing_payload_bounds():
    for payload in ([],{'x':'a'*3000}):
        with patch('urllib.request.OpenerDirector.open',side_effect=AssertionError('Invalid body reached network')) as network:
            assert forward_native_ris('solvers/sionna/jobs','POST',payload)==forward_native_ris('jobs','POST',payload)
            assert forward_native_ris('solvers/sionna/jobs','POST',payload)[1]==422
            network.assert_not_called()


def test_mechanism_fields_and_typed_service_codes_pass_through_unchanged(monkeypatch):
    monkeypatch.setenv('WITWIN_RIS_SERVICE_URL','http://127.0.0.1:8800')
    payload={'scenePreset':'house_reference','gridStepM':1.,'maxCandidates':1,'frequencyHz':60e9,'phaseDesign':'closed_form_focus_v1','angleLimitDeg':60,
             'risPlacement':{'positionM':[8.5,.12,1.2],'yawDeg':90.},'baselineModel':'wall_penetration_v1','maxReflectionDepth':1}
    refused={'error':'baselineModel wall_penetration_v1 is supported only for house_reference','code':'witwin_unsupported_request'}
    seen=[]
    def opened(request,timeout):
        seen.append(yaml_wire.decode_body(request.data,content_type=request.get_header('Content-type')))
        return _Response(refused,422)
    with patch('urllib.request.OpenerDirector.open',side_effect=opened):
        data,code=forward_native_ris('solvers/witwin-rayd/jobs','POST',payload)
    assert seen==[payload] and (data,code)==(refused,422)
    unavailable={'error':'WiTwin Channel CUDA backend is unavailable; there is no CPU fallback','code':'witwin_service_unavailable'}
    with patch('urllib.request.OpenerDirector.open',return_value=_Response(unavailable,503)):
        data,code=forward_native_ris('solvers/witwin-rayd/jobs','POST',payload)
    assert (data,code)==(unavailable,503) and 'coverage' not in data


def test_both_engines_report_readiness_independently(monkeypatch):
    monkeypatch.setenv('SIONNA_RIS_SERVICE_URL','http://127.0.0.1:8797');monkeypatch.setenv('WITWIN_RIS_SERVICE_URL','http://127.0.0.1:8800')
    def opened(request,timeout):
        if request.full_url.startswith('http://127.0.0.1:8797/'):return _Response({'schema':'metaclaw.sionna-ris-status/1','ready':True,'supportedScenePresets':['house_reference']})
        raise OSError('connection refused')
    with patch('urllib.request.OpenerDirector.open',side_effect=opened):
        sionna,code=forward_native_ris('solvers/sionna/status','GET');witwin,other=forward_native_ris('solvers/witwin-rayd/status','GET')
    assert code==other==200 and sionna['ready'] is True and witwin['ready'] is False and witwin['solverId']=='witwin-rayd'
