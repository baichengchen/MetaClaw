"""Adapter timer boundaries with synthetic managed output; no native launch."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from metaclaw_core import antenna_power_response, yaml_io
from metaclaw_hfss.runtime import design_host
from simulation import antenna_hfss as A
from simulation.adapters.hfss_construction import antenna_isolation
from simulation.test_antenna_hfss_api_provenance import fixture


@pytest.mark.parametrize('recovery',[False,True])
@pytest.mark.parametrize('native_seconds',[7.25,None])
def test_legacy_elapsed_value_keeps_actual_partial_boundary_and_durable_scope(tmp_path,monkeypatch,recovery,native_seconds):
    scene,candidate,settings,native=fixture(tmp_path,recovery=recovery)
    if native_seconds is not None:native['native_report']['elapsed_seconds']=native_seconds
    clock=[0.];events=[]
    def advance(name,seconds):events.append(name);clock[0]+=seconds
    build=A.build_antenna_scene;write=A._write;provenance=A._api_provenance
    validate=A.validate_result;power=antenna_power_response.from_harmonic
    def compile_input(*args,**kwargs):advance('compile_input',2.);return build(*args,**kwargs)
    def save(path,value):
        advance(path.name,19. if path.name=='antenna-result.yaml' else 5. if path.name=='hfss-execution.yaml' else 1.)
        return write(path,value)
    def dispatch(*args,**kwargs):advance('managed_dispatch',11.);return deepcopy(native)
    def api(*args):advance('api_provenance',7.);return provenance(*args)
    def final_validation(*args):advance('final_validation',13.);return validate(*args)
    def normalize(*args):advance('power_normalization',17.);return power(*args)
    monkeypatch.setattr(A,'time',SimpleNamespace(monotonic=lambda:clock[0]))
    monkeypatch.setattr(A,'build_antenna_scene',compile_input);monkeypatch.setattr(A,'_write',save)
    monkeypatch.setattr(A,'_api_provenance',api);monkeypatch.setattr(A,'validate_result',final_validation)
    monkeypatch.setattr(design_host,'run_registered_or_pinned',dispatch)
    monkeypatch.setattr(antenna_isolation,'environment_receipt',lambda *a:{'fixture_only':True})
    monkeypatch.setattr(antenna_power_response,'from_harmonic',normalize)
    result=A.HfssAntennaAdapter().evaluate(scene,candidate,settings,tmp_path/'result',lambda _:None,None)
    resources=result['resources'];scope=resources['timing_scope'];interval=scope['elapsed_seconds']
    # 11 dispatch + 5 execution receipt + 7 API checks. Earlier preparation and
    # later 13 validation + 17 normalization + 19 final write remain excluded.
    assert resources['elapsed_seconds']==23. and resources['native_elapsed_seconds']==native_seconds
    assert clock[0]>resources['elapsed_seconds']+49.
    assert scope['schema']=='metaclaw.antenna-hfss-timing-scope/1'
    assert interval['metric']=='adapter_dispatch_interval' and interval['complete_request_to_verified_output'] is False
    assert interval['native_run_id']==result['evidence']['native_run_id']
    assert interval['execution_kind']==('extraction_only' if recovery else 'fresh_solve')
    assert scope['native_elapsed_seconds']['complete_request_to_verified_output'] is False
    assert 'Final antenna-result serialization' in interval['excluded']
    assert 'Caller delivery and structural verification' in interval['excluded']
    assert events.index('api_provenance')<events.index('final_validation')<events.index('power_normalization')<events.index('antenna-result.yaml')
    saved=yaml_io.loads((tmp_path/'result/antenna-result.yaml').read_text(encoding='utf-8'))
    assert saved['resources']==resources
    legacy=deepcopy(result);legacy['resources'].pop('timing_scope')
    assert validate(scene,candidate,A.HfssAntennaAdapter.solver,legacy)['resources']==legacy['resources']
    assert not {'T_user','t_user','request_to_verified_output_s'} & set(resources)
