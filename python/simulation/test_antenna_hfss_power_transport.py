"""Production facade preserves powers and separate saved-solution ownership."""
from copy import deepcopy
import pytest
from metaclaw_core.tests.test_antenna_power_response import harmonic
from simulation.test_antenna_hfss_copper import compiled
from simulation.antenna_hfss import HfssAntennaAdapter
from metaclaw_hfss.runtime import design_host
from simulation.adapters.hfss_construction import antenna_isolation


@pytest.mark.parametrize('recovery',[False,True])
def test_facade_delivers_measured_power_response_and_truthful_ownership(tmp_path,monkeypatch,recovery):
    request=compiled()['simir']['metadata']['canonical_design']['request']
    scene,candidate=request['scene'],request['candidate']
    settings={'hfss_numerics':deepcopy(request['hfss_numerics'])}
    if recovery:
        settings['hfss_numerics'].update(execution_policy='isolated_readonly_dso_v1',
            retained_export={'action':'reopen_existing_solution_only','source_run_root':str(tmp_path/'original')})
    run_id='extraction-identity' if recovery else 'analysis-identity'
    # Canonical API reply as client.reply_for_result produces it (software fixture).
    api=dict(schema='metaclaw.hfss.reply/1',request_id='hfss-request-fixture',
        operation='extract' if recovery else 'solve_fresh',
        execution_kind='extraction_only' if recovery else 'fresh_solve',native_status='completed',run_id=run_id,
        solve_id=None if recovery else run_id,original_solve_id='analysis-identity' if recovery else None,
        design_readback_sha256=None,production_export_role='production_complex_rf',
        artifacts=[dict(role='production_complex_rf',path=str(tmp_path/'native/exports/antenna-complex-rf.yaml'),
                        sha256='d'*64,size_bytes=3)],
        payload={'execution_ownership':{'fresh_auxiliary_analyze_calls':0}} if recovery else None,error=None)
    result=dict(success=True,solver_execution_verified=not recovery,
        retained_solution_export_verified=recovery,artifact_integrity_observed=True,
        execution_id=run_id,hfss_api_reply=api,
        antenna_rf=dict(schema='metaclaw.hfss-antenna-complex-rf/1',scene=scene,candidate=candidate,
            frequencies_hz=[60e9],s11=[[.1,0.]],impedance_ohm=[[61.11111111111111,0.]],
            reference_ohm=50.,solution='Setup : LastAdaptive',native_expressions={},power=harmonic()),
        native_report={'construction':{'original_native_run_id':'analysis-identity'},
            'setups':[],'native_reopen':{},'readonly_resource_closure':{'verified':True}},
        paths={'native_report':str(tmp_path/'native-report.yaml')},
        host_execution={'process_release_verified':True})
    monkeypatch.setattr(design_host,'run_registered_or_pinned',lambda *a,**k:result)
    monkeypatch.setattr(antenna_isolation,'environment_receipt',lambda *a:{'test_fixture':True})
    response=HfssAntennaAdapter().evaluate(scene,candidate,settings,tmp_path/'new',lambda _:None,None)
    assert response['power']==harmonic()
    assert response['power_response']['raw_units']=='W'
    assert response['power_response']['normalized_power_w']['copper']==[.05]
    evidence=response['evidence']
    assert evidence['fresh_solve_performed'] is (not recovery)
    if recovery:
        assert evidence['native_run_id']=='extraction-identity'
        assert evidence['analysis_owner']['native_run_id']=='analysis-identity'
        assert evidence['extraction_execution']==dict(native_run_id='extraction-identity',
            operation='retained_solution_export_only',fresh_solve_performed=False)
    else:
        assert evidence['native_run_id']=='analysis-identity'
        assert 'extraction_execution' not in evidence
    assert evidence['hfss_api']['run_id']==evidence['native_run_id']
