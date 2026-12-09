"""Exercise the real host producer through P0 planning, with all native work fake."""
from pathlib import Path
from types import SimpleNamespace
import pytest
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_native import request
from metaclaw_hfss.runtime import design_campaign as campaign
from simulation.adapters.hfss_construction import canonical_design


def test_rfic_resource_journal_uses_same_allowlisted_family_as_worker(monkeypatch,tmp_path):
    root=tmp_path/'case';runtime=root/'bound-runtime';(runtime/'hfss').mkdir(parents=True)
    (runtime/'hfss/simir_input.yaml').write_text('source: fake-only\n')
    (root/'tmp').mkdir()
    p=SimpleNamespace(run_id='design-fake-only',runtime=runtime,root=root,simir=request(),
        package=SimpleNamespace(manifest_sha256='a'*64),runner_sha='b'*64,python_executable=Path('fake-python.exe'),
        python_identity={'sha256':'c'*64},dependency_path=root/'dependencies.yaml',
        dependency={'lock_sha256':'d'*64},runtime_options={})
    class Mutex:
        abandoned=False
        def __enter__(self):return self
        def __exit__(self,*args):pass
    class ReachedPlan(Exception):pass
    monkeypatch.setattr(campaign,'HostGlobalCampaignMutex',Mutex)
    monkeypatch.setattr(campaign,'inventory_aedt_family',lambda:[])
    monkeypatch.setattr(campaign.journal,'reconcile_before_launch',lambda **kw:{'status':'clean','launch_permitted_this_invocation':True})
    monkeypatch.setattr(campaign.journal,'observe_manual_four_acf',lambda *a,**k:None)
    def write(path,value):return {'path':str(path),'sha256':'e'*64,'byte_count':1}
    monkeypatch.setattr(campaign,'write',write)
    monkeypatch.setattr(campaign,'license_request',lambda *a:(root/'fake-request.yaml',{'sha256':'f'*64,'byte_count':1}))
    monkeypatch.setattr(campaign,'isolated_license_gate_command',lambda **kw:['never-executed'])
    monkeypatch.setattr(campaign.cr,'build_pinned_runner_environment',lambda **kw:{})
    monkeypatch.setattr(campaign.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=0,
        stdout=campaign.native_data.document_bytes({'accepted':True}),stderr=b''))
    def planned(**kwargs):
        assert kwargs['route_id']==canonical_design.purpose_for('rfic60')
        assert kwargs['requested_cores']==4
        raise ReachedPlan
    monkeypatch.setattr(campaign.cr,'DeferredP0HpcIntentPlan',planned)
    with pytest.raises(ReachedPlan):campaign.execute(p,authorized=True,timeout_seconds=60,log=lambda _:None)
